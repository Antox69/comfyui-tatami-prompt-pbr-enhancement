"""Custom ComfyUI nodes for enhancing the official Comfy Tatami i2mat workflow.

Provides:
- TatamiMaterialPromptBridge: Single material prompt + Prompt-vs-Image strength hub
  supporting both deterministic PBR slider directives (roughness, height, normal,
  basecolor hue/sat/tint, bevel) and upstream Stage 1 generative routing.
- TatamiStage1PromptRouter & TatamiLazyImageSwitch: Lazy single-slider router
  blending Original Image -> Image-Dominant Prompt Edit -> Prompt-Dominant Reference
  via Qwen-Image-Edit-2509 (reusing Tatami's UNET, bypassing Stage 1 at strength 0.0).
- TatamiBaseColorControl: Base color hue shift, saturation, brightness, contrast,
  and colorize/multiply tint control with strict [0.0, 1.0] clamping.
- TatamiNormalMapControl: Physically valid tangent-space normal map strength
  and Substance Designer-style Bevel (Distance inward/outward, Corner Type
  Round/Angular, Profile Linear/Round/Smoothstep/Concave, Smoothing, Normal
  Intensity, Blend, OpenGL/DirectX Y-flip, seamless tiling).
- TatamiHeightMapControl: Height map midpoint (endpoint-preserving gamma bias),
  contrast (signed power S-curve around midpoint), and intensity (linear relief
  amplitude around midpoint), preserving float32 / 16-bit PNG precision.
- TatamiRoughnessMapControl: Roughness map contrast, intensity multiplier, and
  min/max range remapping with strict [0.0, 1.0] clamping.

All nodes are strict identity pass-throughs (or [0, 1]-clamped pass-through for
raw decoded roughness) at their default parameter values.
"""

from __future__ import annotations

import math
import re
from typing import Tuple

import torch
import torch.nn.functional as F


_EPS = 1e-6
_LAZY_UNSET = object()
_NEGATION_RE = re.compile(
    r"\b(do\s+not|don't|dont|no|not|never|avoid|without|keep\s+from|prevent)\b"
)
_CLAUSE_SPLIT_RE = re.compile(r"[,;\n]+|\band\b|\bbut\b", re.IGNORECASE)

_NAMED_COLORS: dict[str, str] = {
    "warm": "#FFB878",
    "cool": "#8CB8FF",
    "cold": "#8CB8FF",
    "red": "#E04848",
    "reddish": "#E04848",
    "crimson": "#B82838",
    "rust": "#A8502C",
    "orange": "#F08A38",
    "orangish": "#F08A38",
    "amber": "#E8A438",
    "gold": "#E6B848",
    "golden": "#E6B848",
    "yellow": "#EED858",
    "yellowish": "#EED858",
    "green": "#58A858",
    "greenish": "#58A858",
    "moss": "#6A8A48",
    "mossy": "#6A8A48",
    "olive": "#808A44",
    "teal": "#3C9898",
    "cyan": "#48C8D8",
    "blue": "#4880D8",
    "bluish": "#4880D8",
    "navy": "#304888",
    "purple": "#8858C8",
    "purplish": "#8858C8",
    "violet": "#8858C8",
    "pink": "#E080A8",
    "pinkish": "#E080A8",
    "brown": "#8C603C",
    "brownish": "#8C603C",
    "sepia": "#A88058",
    "tan": "#C8A478",
    "gray": "#808080",
    "grey": "#808080",
    "white": "#FFFFFF",
    "black": "#202020",
}

_COLOR_NAME_RE = re.compile(
    r"\b(" + "|".join(sorted(_NAMED_COLORS.keys(), key=len, reverse=True)) + r")\b"
)
_HEX_COLOR_RE = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")


def _split_rgb_alpha(image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
    if image.ndim != 4 or image.shape[-1] < 3:
        raise ValueError(
            f"Expected IMAGE tensor shaped [B, H, W, C] with C >= 3, got {tuple(image.shape)}"
        )
    rgb = image[..., :3]
    alpha = image[..., 3:] if image.shape[-1] > 3 else None
    return rgb, alpha


def _rejoin_alpha(rgb: torch.Tensor, alpha: torch.Tensor | None) -> torch.Tensor:
    if alpha is None:
        return rgb
    return torch.cat((rgb, alpha), dim=-1)


def _intensity_word_scale(clause: str) -> float:
    if re.search(r"\b(subtle|slightly|lightly|gentle|gently|mild|a\s+bit|little|minor)\b", clause):
        return 0.5
    if re.search(r"\b(strong|strongly|heavily|very|much|dramatic|dramatically|extreme|high|deep|deeply)\b", clause):
        return 1.5
    return 1.0


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _parse_color_to_rgb01(color_str: str) -> Tuple[float, float, float] | None:
    """Parse hex (#RGB / #RRGGBB) or named color to float tuple in [0, 1]."""
    raw = (color_str or "").strip().lower()
    if not raw:
        return None
    if raw in _NAMED_COLORS:
        raw = _NAMED_COLORS[raw].lower()
    m = _HEX_COLOR_RE.fullmatch(raw)
    if not m:
        return None
    hx = m.group(1)
    if len(hx) == 3:
        hx = "".join(c * 2 for c in hx)
    return (
        int(hx[0:2], 16) / 255.0,
        int(hx[2:4], 16) / 255.0,
        int(hx[4:6], 16) / 255.0,
    )


def _rgb_to_hsv(rgb: torch.Tensor) -> torch.Tensor:
    """Convert float32 RGB tensor [..., 3] in [0, 1] to HSV [..., 3] in [0, 1]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = torch.maximum(torch.maximum(r, g), b)
    minc = torch.minimum(torch.minimum(r, g), b)
    delta = maxc - minc

    h = torch.zeros_like(maxc)
    nz = delta > _EPS
    safe_d = torch.where(nz, delta, torch.ones_like(delta))

    mask_r = nz & (maxc == r)
    mask_g = nz & (maxc == g) & ~mask_r
    mask_b = nz & ~mask_r & ~mask_g

    h = torch.where(mask_r, ((g - b) / safe_d) % 6.0, h)
    h = torch.where(mask_g, ((b - r) / safe_d) + 2.0, h)
    h = torch.where(mask_b, ((r - g) / safe_d) + 4.0, h)
    h = (h / 6.0) % 1.0

    s = torch.where(maxc > _EPS, delta / torch.clamp(maxc, min=_EPS), torch.zeros_like(maxc))
    return torch.stack((h, s, maxc), dim=-1)


def _hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    """Convert float32 HSV tensor [..., 3] in [0, 1] to RGB [..., 3] in [0, 1]."""
    h = (hsv[..., 0] % 1.0) * 6.0
    s = torch.clamp(hsv[..., 1], 0.0, 1.0)
    v = torch.clamp(hsv[..., 2], 0.0, 1.0)

    i = torch.floor(h).long() % 6
    f = h - torch.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    r = torch.zeros_like(v)
    g = torch.zeros_like(v)
    b = torch.zeros_like(v)

    m0 = i == 0
    m1 = i == 1
    m2 = i == 2
    m3 = i == 3
    m4 = i == 4
    m5 = i == 5

    r = torch.where(m0 | m5, v, torch.where(m1, q, torch.where(m2 | m3, p, t)))
    g = torch.where(m1 | m2, v, torch.where(m0, t, torch.where(m3, q, p)))
    b = torch.where(m3 | m4, v, torch.where(m2, t, torch.where(m5, q, p)))
    return torch.stack((r, g, b), dim=-1)


def _gaussian_blur_hwc(
    vec_hwc: torch.Tensor, radius: float, seamless: bool = True
) -> torch.Tensor:
    """Separable 2D Gaussian blur on [B, H, W, C] float32 tensor with optional circular wrap."""
    if radius <= _EPS:
        return vec_hwc
    sigma = float(radius)
    half = max(1, int(math.ceil(sigma * 2.5)))
    # Keep kernel size within tensor spatial dimensions for safety on tiny test images.
    h, w = vec_hwc.shape[1], vec_hwc.shape[2]
    max_half = max(1, min(h, w) - 1)
    if seamless:
        half = min(half, max_half)
    else:
        half = min(half, max_half)

    coords = torch.arange(-half, half + 1, device=vec_hwc.device, dtype=vec_hwc.dtype)
    k = torch.exp(-0.5 * (coords / max(sigma, _EPS)) ** 2)
    k = k / k.sum()

    c = vec_hwc.shape[-1]
    x = vec_hwc.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
    pad_mode = "circular" if seamless else "replicate"

    # Horizontal pass
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    x = F.pad(x, (half, half, 0, 0), mode=pad_mode)
    x = F.conv2d(x, kx, groups=c)

    # Vertical pass
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.pad(x, (0, 0, half, half), mode=pad_mode)
    x = F.conv2d(x, ky, groups=c)

    return x.permute(0, 2, 3, 1).contiguous()


def _rnm_blend(base_n: torch.Tensor, detail_n: torch.Tensor) -> torch.Tensor:
    """Reoriented Normal Mapping combining base and detail tangent-space normals [..., 3]."""
    t = base_n + torch.tensor([0.0, 0.0, 1.0], device=base_n.device, dtype=base_n.dtype)
    u = detail_n * torch.tensor([-1.0, -1.0, 1.0], device=base_n.device, dtype=base_n.dtype)
    dot_tu = (t * u).sum(dim=-1, keepdim=True)
    tz = torch.clamp(t[..., 2:3], min=1e-4)
    out = t * (dot_tu / tz) - u
    return F.normalize(out, dim=-1, eps=1e-8)


def _scharr_normal_from_height(
    h_b1hw: torch.Tensor, intensity: float, seamless: bool = True
) -> torch.Tensor:
    """Compute OpenGL (+Y up) tangent-space normal map [B, H, W, 3] from height [B, 1, H, W]."""
    h, w = h_b1hw.shape[-2], h_b1hw.shape[-1]
    pad_mode = "circular" if (seamless and min(h, w) >= 2) else "replicate"
    padded = F.pad(h_b1hw, (1, 1, 1, 1), mode=pad_mode)

    kx = torch.tensor(
        [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
        device=h_b1hw.device,
        dtype=h_b1hw.dtype,
    ).view(1, 1, 3, 3) / 32.0
    ky = torch.tensor(
        [[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]],
        device=h_b1hw.device,
        dtype=h_b1hw.dtype,
    ).view(1, 1, 3, 3) / 32.0

    gx = F.conv2d(padded, kx).squeeze(1)
    gy = F.conv2d(padded, ky).squeeze(1)

    res_scale = max(0.5, min(h, w) / 256.0)
    scale = float(intensity) * res_scale
    nx = -gx * scale
    ny = gy * scale
    nz = torch.ones_like(nx)
    return F.normalize(torch.stack((nx, ny, nz), dim=-1), dim=-1, eps=1e-8)


def _frankot_chellappa_height(
    nx: torch.Tensor, ny: torch.Tensor, nz: torch.Tensor, seamless: bool = True
) -> torch.Tensor:
    """Integrate tangent-space normals [B, H, W] to normalized height [B, 1, H, W] via FFT."""
    safe_nz = torch.clamp(nz, min=0.05)
    p = -nx / safe_nz
    q = ny / safe_nz

    b, h, w = p.shape
    if not seamless:
        # Mirror-symmetrize slopes so non-seamless borders satisfy Neumann conditions.
        px = torch.cat((p, -p.flip(-1)), dim=-1)
        p_full = torch.cat((px, px.flip(-2)), dim=-2)
        qx = torch.cat((q, q.flip(-1)), dim=-1)
        q_full = torch.cat((qx, -qx.flip(-2)), dim=-2)
    else:
        p_full = p
        q_full = q

    fh, fw = p_full.shape[-2], p_full.shape[-1]
    fy = torch.fft.fftfreq(fh, d=1.0, device=p.device, dtype=p.dtype) * (2.0 * math.pi)
    fx = torch.fft.fftfreq(fw, d=1.0, device=p.device, dtype=p.dtype) * (2.0 * math.pi)
    wy, wx = torch.meshgrid(fy, fx, indexing="ij")
    denom = wx * wx + wy * wy
    denom = torch.where(denom > 1e-12, denom, torch.ones_like(denom))

    P = torch.fft.fft2(p_full)
    Q = torch.fft.fft2(q_full)
    Z = (-1j * wx * P - 1j * wy * Q) / denom
    Z[..., 0, 0] = 0.0 + 0.0j
    z_full = torch.fft.ifft2(Z).real
    z = z_full[..., :h, :w]

    z_min = z.amin(dim=(-2, -1), keepdim=True)
    z_max = z.amax(dim=(-2, -1), keepdim=True)
    span = torch.clamp(z_max - z_min, min=1e-5)
    return torch.clamp((z - z_min) / span, 0.0, 1.0).unsqueeze(1)


def _morph_extreme_separable(
    h_b1hw: torch.Tensor, radius: int, maximize: bool, seamless: bool
) -> torch.Tensor:
    """Fast separable local minimum or maximum over (2*radius+1) neighborhood."""
    hh, ww = h_b1hw.shape[-2], h_b1hw.shape[-1]
    rx = min(int(radius), max(1, ww - 1)) if seamless else int(radius)
    ry = min(int(radius), max(1, hh - 1)) if seamless else int(radius)
    pad_mode = "circular" if seamless else "replicate"

    x = h_b1hw if maximize else -h_b1hw
    x = F.pad(x, (rx, rx, 0, 0), mode=pad_mode)
    x = F.max_pool2d(x, kernel_size=(1, 2 * rx + 1), stride=1)
    x = F.pad(x, (0, 0, ry, ry), mode=pad_mode)
    x = F.max_pool2d(x, kernel_size=(2 * ry + 1, 1), stride=1)
    return x if maximize else -x


def _morph_chamfer_3x3(
    h_b1hw: torch.Tensor,
    radius_px: int,
    outward: bool,
    corner_type: str,
    seamless: bool,
) -> torch.Tensor:
    """Grayscale 8-neighbor chamfer erosion (inward) or dilation (outward)."""
    h_min = h_b1hw.amin(dim=(-2, -1), keepdim=True)
    h_max = h_b1hw.amax(dim=(-2, -1), keepdim=True)
    span = torch.clamp(h_max - h_min, min=0.15)
    step1 = span / float(max(1, radius_px))
    diag_mult = math.sqrt(2.0) if corner_type == "Round" else 1.0
    step_d = step1 * diag_mult

    hh, ww = h_b1hw.shape[-2], h_b1hw.shape[-1]
    pad_mode = "circular" if (seamless and min(hh, ww) >= 2) else "replicate"
    u = h_b1hw
    cmp_fn = torch.maximum if outward else torch.minimum
    sgn = -1.0 if outward else 1.0
    s1 = sgn * step1
    sd = sgn * step_d

    for _ in range(radius_px):
        p = F.pad(u, (1, 1, 1, 1), mode=pad_mode)
        nxt = cmp_fn(u, p[:, :, 0:-2, 1:-1] + s1)
        nxt = cmp_fn(nxt, p[:, :, 2:, 1:-1] + s1)
        nxt = cmp_fn(nxt, p[:, :, 1:-1, 0:-2] + s1)
        nxt = cmp_fn(nxt, p[:, :, 1:-1, 2:] + s1)
        nxt = cmp_fn(nxt, p[:, :, 0:-2, 0:-2] + sd)
        nxt = cmp_fn(nxt, p[:, :, 0:-2, 2:] + sd)
        nxt = cmp_fn(nxt, p[:, :, 2:, 0:-2] + sd)
        nxt = cmp_fn(nxt, p[:, :, 2:, 2:] + sd)
        u = nxt
    return torch.clamp(u, 0.0, 1.0)


def _apply_bevel_profile(t: torch.Tensor, profile: str) -> torch.Tensor:
    t = torch.clamp(t, 0.0, 1.0)
    if profile == "Round":
        return torch.sqrt(torch.clamp(1.0 - (1.0 - t) ** 2, min=0.0))
    if profile == "Smoothstep":
        return t * t * (3.0 - 2.0 * t)
    if profile == "Concave":
        return 1.0 - torch.sqrt(torch.clamp(1.0 - t * t, min=0.0))
    return t


def _substance_bevel_height(
    h_b1hw: torch.Tensor,
    distance: float,
    corner_type: str,
    profile: str,
    seamless: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Substance Designer-style beveled height and raw chamfer activity diff."""
    hh, ww = h_b1hw.shape[-2], h_b1hw.shape[-1]
    base_px = max(8.0, 32.0 * min(hh, ww) / 1024.0)
    radius_px = max(2, int(round(abs(float(distance)) * base_px)))
    outward = float(distance) > 0.0

    u_lin = _morph_chamfer_3x3(h_b1hw, radius_px, outward, corner_type, seamless)
    if outward:
        h_hi = _morph_extreme_separable(h_b1hw, radius_px, maximize=True, seamless=seamless)
        u_clamped = torch.clamp(u_lin, min=h_b1hw, max=h_hi)
        denom = torch.clamp(h_hi - h_b1hw, min=1e-5)
        t = torch.clamp((u_clamped - h_b1hw) / denom, 0.0, 1.0)
        phi = _apply_bevel_profile(t, profile)
        h_bev = h_b1hw + phi * (h_hi - h_b1hw)
    else:
        h_lo = _morph_extreme_separable(h_b1hw, radius_px, maximize=False, seamless=seamless)
        u_clamped = torch.clamp(u_lin, min=h_lo, max=h_b1hw)
        denom = torch.clamp(h_b1hw - h_lo, min=1e-5)
        t = torch.clamp((u_clamped - h_lo) / denom, 0.0, 1.0)
        phi = _apply_bevel_profile(t, profile)
        h_bev = h_lo + phi * (h_b1hw - h_lo)

    h_bev = torch.clamp(h_bev, 0.0, 1.0)
    diff_raw = torch.abs(h_bev - h_b1hw)
    return h_bev, diff_raw


def _parse_material_prompt(prompt: str, influence: float) -> dict:
    """Parse optional material prompt into deterministic PBR deltas + status report."""
    deltas = {
        "normal_strength": 0.0,
        "normal_bevel_distance": 0.0,
        "height_intensity": 0.0,
        "height_contrast": 0.0,
        "height_midpoint": 0.0,
        "roughness_intensity": 0.0,
        "roughness_contrast": 0.0,
        "basecolor_hue": 0.0,
        "basecolor_saturation": 0.0,
        "basecolor_tint_color": "",
        "basecolor_tint_strength": 0.0,
    }
    applied: list[str] = []
    preserved: list[str] = []
    unsupported: list[str] = []
    skipped_negated: list[str] = []

    raw_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(prompt) if c.strip()]
    for clause in raw_clauses:
        low = clause.lower()

        if re.search(r"\b(preserve|keep|maintain|retain)\b", low):
            preserved.append(clause)
            continue

        if _NEGATION_RE.search(low):
            skipped_negated.append(clause)
            continue

        scale = _intensity_word_scale(low) * influence
        matched_any = False

        # --- Roughness directives ---
        rough_word = bool(re.search(r"\b(roughness|rough|rougher|matte|dull|duller|chalky)\b", low))
        smooth_word = bool(re.search(r"\b(smooth|smoother|gloss|glossy|glossier|shiny|shinier|polished|wet|slick)\b", low))
        inc_word = bool(re.search(r"\b(increase|raise|boost|higher|more|enhance|add)\b", low))
        dec_word = bool(re.search(r"\b(decrease|lower|reduce|less|soften|flatten|dampen|tone\s+down)\b", low))
        contrast_word = bool(re.search(r"\b(contrast|variation|separation)\b", low))

        if rough_word and contrast_word:
            d = (-0.15 if dec_word else 0.15) * scale
            deltas["roughness_contrast"] += d
            applied.append(f"'{clause}' -> roughness_contrast {d:+.2f}")
            matched_any = True
        elif rough_word and dec_word:
            d = -0.20 * scale
            deltas["roughness_intensity"] += d
            applied.append(f"'{clause}' -> roughness_intensity {d:+.2f}")
            matched_any = True
        elif rough_word and (inc_word or re.search(r"\b(rougher|matte|duller|chalky)\b", low)):
            d = 0.20 * scale
            deltas["roughness_intensity"] += d
            applied.append(f"'{clause}' -> roughness_intensity {d:+.2f}")
            matched_any = True
        elif smooth_word and not re.search(r"\b(bevel|edges?|chamfer|normals?)\b", low):
            d = -0.20 * scale
            deltas["roughness_intensity"] += d
            applied.append(f"'{clause}' -> roughness_intensity {d:+.2f}")
            matched_any = True

        # --- Base Color: Hue directives ---
        hue_word = bool(re.search(r"\b(hue|warmer|cooler)\b", low))
        if hue_word:
            num_m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:deg|degrees|°)?", low)
            if num_m and "hue" in low:
                dh = float(num_m.group(1)) * influence
            elif re.search(r"\b(cool|cooler|blue|cyan|cold|decrease|lower|shift\s+down|left|-)\b", low):
                dh = -25.0 * scale
            else:
                dh = 25.0 * scale
            deltas["basecolor_hue"] += dh
            applied.append(f"'{clause}' -> basecolor_hue {dh:+.1f} deg")
            matched_any = True

        # --- Base Color: Saturation directives ---
        sat_word = bool(
            re.search(
                r"\b(saturation|saturated|desaturate|desaturated|vibrant|vibrance|vivid|muted|monochrome|grayscale|greyscale)\b",
                low,
            )
        )
        if sat_word:
            if re.search(r"\b(monochrome|grayscale|greyscale)\b", low):
                ds = -1.0
            elif re.search(r"\b(desaturate|desaturated|muted|dull|pale)\b", low) or (
                "sat" in low and dec_word
            ):
                ds = -0.35 * scale
            else:
                ds = 0.35 * scale
            deltas["basecolor_saturation"] += ds
            applied.append(f"'{clause}' -> basecolor_saturation {ds:+.2f}")
            matched_any = True

        # --- Base Color: Tint / Colorize directives ---
        explicit_recolor = bool(
            re.search(
                r"\b(?:make\s+it|turn\s+it|change\s+(?:the\s+)?color\s+to|shift\s+color\s+to|colorize|recolor|dye|paint|more)\b",
                low,
            )
        )
        is_color_directive = bool(
            ("tint" in low)
            or explicit_recolor
            or (not hue_word and re.search(r"\b(?:color|tone|cast|look|finish|basecolor|albedo|wash|shade)\b", low))
            or (
                not hue_word
                and re.search(
                    r"\b(?:sepia|bluish|reddish|greenish|yellowish|purplish|pinkish|brownish|orangish|mossy|golden)\b",
                    low,
                )
            )
        )
        if is_color_directive:
            hex_m = _HEX_COLOR_RE.search(clause)
            name_m = _COLOR_NAME_RE.search(low)
            base_strength = 0.85 if explicit_recolor else 0.65
            if hex_m:
                deltas["basecolor_tint_color"] = hex_m.group(0).upper()
                dt = base_strength * scale
                deltas["basecolor_tint_strength"] += dt
                applied.append(
                    f"'{clause}' -> basecolor_tint {deltas['basecolor_tint_color']} (+{dt:.2f})"
                )
                matched_any = True
            elif name_m:
                cname = name_m.group(1)
                deltas["basecolor_tint_color"] = _NAMED_COLORS[cname]
                dt = base_strength * scale
                deltas["basecolor_tint_strength"] += dt
                applied.append(
                    f"'{clause}' -> basecolor_tint {cname} ({deltas['basecolor_tint_color']}, +{dt:.2f})"
                )
                matched_any = True

        # --- Normal: Substance Bevel / edge-softening directives ---
        bevel_word = bool(
            re.search(
                r"\b(bevel|bevels|beveled|bevelled|chamfer|chamfered|round(?:ed)?\s+edges?|soften\s+edges?|smooth\s+edges?)\b",
                low,
            )
        )
        if bevel_word:
            num_m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(px|pixels?)?\b", low)
            sign = 1.0 if re.search(r"\b(outward|outwards|positive|expand|convex)\b", low) else -1.0
            if dec_word:
                db = 0.15 * scale
            elif num_m:
                val = float(num_m.group(1))
                unit = (num_m.group(2) or "").lower()
                if unit or abs(val) > 1.0:
                    val = val / 16.0
                db = (val * influence) if num_m.group(1).startswith(("+", "-")) else (sign * val * influence)
            else:
                db = sign * 0.30 * scale
            deltas["normal_bevel_distance"] += db
            applied.append(f"'{clause}' -> normal_bevel_distance {db:+.2f}")
            matched_any = True

        # --- Additive / generative surface features (handled when Stage 1 blend > 0) ---
        is_additive = bool(
            not matched_any
            and re.search(
                r"\b(add|create|generate|introduce|insert|paint|grow|make\s+new)\b",
                low,
            )
            and re.search(
                r"\b(pores?|cracks?|scratches?|chips?|moss|dirt|rust|dust|grime|stains?|patina|wear|bumps?|pits?|holes?|veins?|grain|dents?|peeling)\b",
                low,
            )
        )
        if is_additive:
            unsupported.append(clause)
            continue

        # --- Existing fine-detail emphasis (scratches, chipped edges, pores, cracks, relief) ---
        detail_emphasis = bool(
            not bevel_word
            and re.search(
                r"\b(enhance|emphasize|emphasise|accentuate|sharpen|boost|stronger|deeper|deepen|crisper|pronounced|bring\s+out)\b",
                low,
            )
            and re.search(
                r"\b(scratch(?:es)?|chipped|chips?|edges?|cracks?|crevices?|pores?|micro[- ]?detail|surface\s+detail|relief|grooves?|pits?|pitting|grain|bumps?)\b",
                low,
            )
        )
        if detail_emphasis:
            dn = 0.20 * scale
            dhc = 0.12 * scale
            deltas["normal_strength"] += dn
            deltas["height_contrast"] += dhc
            applied.append(
                f"'{clause}' -> normal_strength {dn:+.2f}, height_contrast {dhc:+.2f} (enhances existing texture signal only)"
            )
            matched_any = True

        # --- Explicit Normal directives ---
        if re.search(r"\bnormals?\b", low) and not bevel_word:
            if dec_word or re.search(r"\b(softer|flatter|weaker)\b", low):
                dn = -0.20 * scale
            else:
                dn = 0.20 * scale
            deltas["normal_strength"] += dn
            applied.append(f"'{clause}' -> normal_strength {dn:+.2f}")
            matched_any = True

        # --- Explicit Height / Depth directives ---
        if re.search(r"\b(height|depth|displacement)\b", low):
            if "midpoint" in low or "midlevel" in low or "offset" in low:
                dm = (-0.08 if dec_word else 0.08) * scale
                deltas["height_midpoint"] += dm
                applied.append(f"'{clause}' -> height_midpoint {dm:+.2f}")
                matched_any = True
            elif contrast_word:
                dhc = (-0.15 if dec_word else 0.15) * scale
                deltas["height_contrast"] += dhc
                applied.append(f"'{clause}' -> height_contrast {dhc:+.2f}")
                matched_any = True
            else:
                dhi = (-0.20 if (dec_word or re.search(r"\b(shallow|shallower|flat|flatter)\b", low)) else 0.20) * scale
                deltas["height_intensity"] += dhi
                applied.append(f"'{clause}' -> height_intensity {dhi:+.2f}")
                matched_any = True

        if not matched_any:
            unsupported.append(clause)

    # Bound accumulated deltas so extreme multi-clause prompts stay predictable.
    deltas["normal_strength"] = round(_clamp(deltas["normal_strength"], -0.8, 1.5), 4)
    deltas["normal_bevel_distance"] = round(_clamp(deltas["normal_bevel_distance"], -1.0, 1.0), 4)
    deltas["height_intensity"] = round(_clamp(deltas["height_intensity"], -0.8, 1.5), 4)
    deltas["height_contrast"] = round(_clamp(deltas["height_contrast"], -0.8, 1.5), 4)
    deltas["height_midpoint"] = round(_clamp(deltas["height_midpoint"], -0.4, 0.4), 4)
    deltas["roughness_intensity"] = round(_clamp(deltas["roughness_intensity"], -0.8, 1.5), 4)
    deltas["roughness_contrast"] = round(_clamp(deltas["roughness_contrast"], -0.8, 1.5), 4)
    deltas["basecolor_hue"] = round(_clamp(deltas["basecolor_hue"], -180.0, 180.0), 4)
    deltas["basecolor_saturation"] = round(_clamp(deltas["basecolor_saturation"], -1.0, 2.0), 4)
    deltas["basecolor_tint_strength"] = round(_clamp(deltas["basecolor_tint_strength"], 0.0, 1.0), 4)

    lines = ["Tatami Material Prompt Report (trained Marigold V2 conditioning preserved):"]
    if applied:
        lines.append("Applied PBR adjustments:")
        lines.extend(f"  - {item}" for item in applied)
    if preserved:
        lines.append("Preservation hints (original Tatami input/conditioning untouched):")
        lines.extend(f"  - '{item}'" for item in preserved)
    if skipped_negated:
        lines.append("Skipped negated clauses:")
        lines.extend(f"  - '{item}'" for item in skipped_negated)
    if unsupported:
        lines.append(
            "Generative prompt clauses (set prompt_vs_image > 0.0 to synthesize via Stage 1 Qwen-Image-Edit-2509):"
        )
        lines.extend(f"  - '{item}'" for item in unsupported)
    if not (applied or preserved or skipped_negated or unsupported):
        lines.append("  No actionable clauses parsed — using original Tatami defaults.")

    return {"deltas": deltas, "report": "\n".join(lines)}


class TatamiMaterialPromptBridge:
    """Single prompt + Prompt-vs-Image strength hub for blended Stage 1 + PBR controls."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "prompt_vs_image": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": (
                            "Single blend slider: 0.0 = Image only (Stage 1 bypassed; deterministic PBR directives only). "
                            "0.01-0.65 = Image dominates, prompt edits surface/style. "
                            "0.66-0.99 = Balanced transition toward prompt. "
                            "1.0 = Prompt dominates, input image serves as visual reference only."
                        ),
                    },
                ),
                "apply_pbr_directives": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Maps PBR slider keywords (e.g. 'increase roughness', 'bevel edges', "
                            "'make it blue' when prompt_vs_image=0) to deterministic post-PBR deltas."
                        ),
                    },
                ),
                "prompt_influence": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Scales the magnitude of parsed PBR directive deltas.",
                    },
                ),
            }
        }

    RETURN_TYPES = (
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "STRING",
        "FLOAT",
        "FLOAT",
        "STRING",
        "FLOAT",
        "FLOAT",
        "STRING",
        "FLOAT",
    )
    RETURN_NAMES = (
        "normal_strength_delta",
        "height_intensity_delta",
        "height_contrast_delta",
        "height_midpoint_delta",
        "roughness_intensity_delta",
        "roughness_contrast_delta",
        "prompt_status",
        "basecolor_hue_delta",
        "basecolor_saturation_delta",
        "basecolor_tint_color",
        "basecolor_tint_strength_delta",
        "normal_bevel_distance_delta",
        "prompt_text",
        "prompt_vs_image",
    )
    FUNCTION = "parse_prompt"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Central optional prompt & blend control for Comfy Tatami. Drives Stage 1 "
        "Qwen-Image-Edit-2509 blending via prompt_vs_image (0.0 = bypassed) while safely "
        "mapping PBR directives to post-processing deltas without altering trained conditioning."
    )

    def parse_prompt(
        self,
        prompt: str = "",
        prompt_vs_image: float = 0.0,
        apply_pbr_directives: bool = True,
        prompt_influence: float = 1.0,
    ):
        text = (prompt or "").strip()
        eff_blend = _clamp(float(prompt_vs_image), 0.0, 1.0)
        if not text:
            return (
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                "No prompt provided — Stage 1 bypassed, using original Tatami defaults.",
                0.0,
                0.0,
                "",
                0.0,
                0.0,
                "",
                0.0,
            )

        if not apply_pbr_directives or prompt_influence == 0.0:
            stage1_msg = (
                f"Stage 1 Qwen-Image-Edit active (prompt_vs_image={eff_blend:.2f})."
                if eff_blend > _EPS
                else "Stage 1 bypassed (prompt_vs_image=0.0)."
            )
            return (
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                f"{stage1_msg} Post-PBR prompt directives disabled — using manual slider values.",
                0.0,
                0.0,
                "",
                0.0,
                0.0,
                text,
                eff_blend,
            )

        parsed = _parse_material_prompt(text, float(prompt_influence))
        d = dict(parsed["deltas"])
        report = parsed["report"]

        # When Stage 1 generative Qwen-Image-Edit is active, Stage 1 already alters base color
        # in the synthesized albedo/texture, so suppress automatic post-tint duplication.
        if eff_blend > _EPS:
            if eff_blend <= 0.65:
                mode_desc = f"Image-Dominant + Prompt Edit (prompt_vs_image={eff_blend:.2f})"
            elif eff_blend < 1.0 - _EPS:
                mode_desc = f"Balanced -> Prompt Transition (prompt_vs_image={eff_blend:.2f})"
            else:
                mode_desc = "Prompt-Dominant + Image Visual Reference (prompt_vs_image=1.00)"
            if d["basecolor_tint_strength"] > _EPS or abs(d["basecolor_hue"]) > _EPS or abs(d["basecolor_saturation"]) > _EPS:
                d["basecolor_hue"] = 0.0
                d["basecolor_saturation"] = 0.0
                d["basecolor_tint_color"] = ""
                d["basecolor_tint_strength"] = 0.0
            report = (
                f"Stage 1 Active: {mode_desc}\n"
                "(Base color edits handled generatively by Stage 1; manual BaseColor sliders remain active.)\n"
                + report
            )

        return (
            d["normal_strength"],
            d["height_intensity"],
            d["height_contrast"],
            d["height_midpoint"],
            d["roughness_intensity"],
            d["roughness_contrast"],
            report,
            d["basecolor_hue"],
            d["basecolor_saturation"],
            d["basecolor_tint_color"],
            d["basecolor_tint_strength"],
            d["normal_bevel_distance"],
            text,
            eff_blend,
        )


class TatamiBaseColorControl:
    """Base color hue shift, saturation, brightness, contrast, and tint controls."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "hue_shift": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -180.0,
                        "max": 180.0,
                        "step": 1.0,
                        "tooltip": "Hue rotation in degrees around the HSV color wheel (0.0 = original).",
                    },
                ),
                "saturation": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.01,
                        "tooltip": "Saturation multiplier. 0.0 = grayscale, 1.0 = original, >1.0 = more vivid.",
                    },
                ),
                "brightness": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.01,
                        "tooltip": "Brightness multiplier (1.0 = original).",
                    },
                ),
                "contrast": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.01,
                        "tooltip": "Contrast around 0.5 (1.0 = original).",
                    },
                ),
                "tint_color": (
                    "STRING",
                    {
                        "default": "#FFFFFF",
                        "multiline": False,
                        "tooltip": "Tint hex (#RRGGBB / #RGB) or color name (e.g. warm, cool, blue, red, gold, rust, moss).",
                    },
                ),
                "tint_strength": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Tint blend strength (0.0 = off, 1.0 = full tint).",
                    },
                ),
                "tint_mode": (
                    ["colorize", "multiply"],
                    {
                        "default": "colorize",
                        "tooltip": "colorize preserves surface luminance/cracks while shifting hue/chroma (works cleanly on warm textures); multiply darkens/tints multiplicatively.",
                    },
                ),
            },
            "optional": {
                "prompt_hue_delta": (
                    "FLOAT",
                    {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "forceInput": True},
                ),
                "prompt_saturation_delta": (
                    "FLOAT",
                    {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01, "forceInput": True},
                ),
                "prompt_tint_color": (
                    "STRING",
                    {"default": "", "forceInput": True},
                ),
                "prompt_tint_strength_delta": (
                    "FLOAT",
                    {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01, "forceInput": True},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "adjust_basecolor"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Adjusts PBR base color hue, saturation, brightness, contrast, and colorize/multiply tint "
        "while preserving detail and keeping values strictly within [0.0, 1.0]. Exact pass-through "
        "at default settings."
    )

    def adjust_basecolor(
        self,
        image: torch.Tensor,
        hue_shift: float = 0.0,
        saturation: float = 1.0,
        brightness: float = 1.0,
        contrast: float = 1.0,
        tint_color: str = "#FFFFFF",
        tint_strength: float = 0.0,
        tint_mode: str = "colorize",
        prompt_hue_delta: float = 0.0,
        prompt_saturation_delta: float = 0.0,
        prompt_tint_color: str = "",
        prompt_tint_strength_delta: float = 0.0,
    ):
        eff_hue = float(hue_shift) + float(prompt_hue_delta)
        eff_sat = _clamp(float(saturation) + float(prompt_saturation_delta), 0.0, 4.0)
        eff_bright = _clamp(float(brightness), 0.0, 4.0)
        eff_contrast = _clamp(float(contrast), 0.0, 4.0)

        p_tint_str = (prompt_tint_color or "").strip()
        p_tint_s = float(prompt_tint_strength_delta)
        eff_tint_strength = _clamp(float(tint_strength) + p_tint_s, 0.0, 1.0)
        active_tint_str = (
            p_tint_str
            if (p_tint_str and p_tint_s > 0.0 and float(tint_strength) <= _EPS)
            else tint_color
        )
        tint_rgb_tuple = _parse_color_to_rgb01(active_tint_str)

        is_identity_hue = math.isclose(eff_hue % 360.0, 0.0, abs_tol=1e-6) or math.isclose(
            eff_hue % 360.0, 360.0, abs_tol=1e-6
        )
        is_identity_tint = eff_tint_strength <= _EPS or tint_rgb_tuple is None or tint_rgb_tuple == (1.0, 1.0, 1.0)
        if (
            is_identity_hue
            and math.isclose(eff_sat, 1.0, abs_tol=1e-7)
            and math.isclose(eff_bright, 1.0, abs_tol=1e-7)
            and math.isclose(eff_contrast, 1.0, abs_tol=1e-7)
            and is_identity_tint
        ):
            return (image.clone(),)

        rgb, alpha = _split_rgb_alpha(image)
        work = torch.clamp(rgb.float(), 0.0, 1.0)

        # 1. Hue shift & saturation in HSV space
        if not is_identity_hue or not math.isclose(eff_sat, 1.0, abs_tol=1e-7):
            hsv = _rgb_to_hsv(work)
            if not is_identity_hue:
                hsv[..., 0] = (hsv[..., 0] + (eff_hue / 360.0)) % 1.0
            if not math.isclose(eff_sat, 1.0, abs_tol=1e-7):
                hsv[..., 1] = torch.clamp(hsv[..., 1] * eff_sat, 0.0, 1.0)
            work = _hsv_to_rgb(hsv)

        # 2. Contrast around 0.5 & brightness multiplier
        if not math.isclose(eff_contrast, 1.0, abs_tol=1e-7):
            work = torch.clamp(0.5 + (work - 0.5) * eff_contrast, 0.0, 1.0)
        if not math.isclose(eff_bright, 1.0, abs_tol=1e-7):
            work = torch.clamp(work * eff_bright, 0.0, 1.0)

        # 3. Colorize or multiply tint
        if not is_identity_tint and tint_rgb_tuple is not None:
            tint_t = torch.tensor(tint_rgb_tuple, device=work.device, dtype=work.dtype).view(1, 1, 1, 3)
            if tint_mode == "multiply":
                tinted = work * tint_t
            else:
                hsv_w = _rgb_to_hsv(work)
                hsv_t = _rgb_to_hsv(tint_t)
                h_t = hsv_t[..., 0]
                s_t = hsv_t[..., 1]
                v_t = float(hsv_t[..., 2].item())
                v_factor = 1.0 if v_t >= 0.5 else (0.15 + 1.7 * v_t)

                new_h = h_t.expand_as(hsv_w[..., 0])
                new_s = torch.where(
                    s_t > _EPS,
                    torch.clamp(s_t * (0.85 + 0.15 * hsv_w[..., 1]), 0.0, 1.0),
                    torch.zeros_like(hsv_w[..., 1]),
                )
                new_v = torch.clamp(hsv_w[..., 2] * v_factor, 0.0, 1.0)
                tinted = _hsv_to_rgb(torch.stack((new_h, new_s, new_v), dim=-1))
            work = work * (1.0 - eff_tint_strength) + tinted * eff_tint_strength

        out_rgb = torch.clamp(work, 0.0, 1.0).to(dtype=rgb.dtype)
        return (_rejoin_alpha(out_rgb, alpha),)


class TatamiNormalMapControl:
    """Tangent-space normal strength and Substance Designer-style Bevel control."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.5,
                        "step": 0.05,
                        "tooltip": (
                            "Tangent-space normal intensity. 1.0 preserves the original Tatami "
                            "normal map. Scales XY slopes only and renormalizes to unit length."
                        ),
                    },
                ),
                "bevel_distance": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.02,
                        "tooltip": (
                            "Substance Designer Bevel Distance. 0.0 disables beveling (exact original). "
                            "Negative = inward chamfer into raised shapes; Positive = outward bevel."
                        ),
                    },
                ),
                "bevel_corner_type": (
                    ["Round", "Angular"],
                    {
                        "default": "Round",
                        "tooltip": "Corner Type matching Substance Designer Bevel: Round (Euclidean) or Angular (Chebyshev mitered).",
                    },
                ),
                "bevel_profile": (
                    ["Linear", "Round", "Smoothstep", "Concave"],
                    {
                        "default": "Linear",
                        "tooltip": "Slope profile along the chamfer transition.",
                    },
                ),
                "bevel_smoothing": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 5.0,
                        "step": 0.1,
                        "tooltip": "Gaussian smoothing applied to the beveled height surface before computing bevel normals.",
                    },
                ),
                "bevel_normal_intensity": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.1,
                        "tooltip": "Resolution-independent slope steepness for generated bevel normals (like Substance Normal Intensity).",
                    },
                ),
                "bevel_blend": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Blend weight of Substance bevel slopes onto original Tatami normals (0.0 = off, 1.0 = full bevel).",
                    },
                ),
                "seamless": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Use circular padding during bevel morphology and gradient computation so tile borders stay seamless.",
                    },
                ),
                "flip_y": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Invert green channel (Y) to toggle between OpenGL (+Y) and DirectX (-Y) conventions.",
                    },
                ),
                "renormalize": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Normalize tangent vectors to unit length (|N| = 1) with +Z hemisphere clamped valid.",
                    },
                ),
            },
            "optional": {
                "height_map": (
                    "IMAGE",
                    {
                        "tooltip": "Optional height map input for Substance Designer Bevel (falls back to FFT normal integration if unlinked).",
                    },
                ),
                "prompt_strength_delta": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -2.0,
                        "max": 2.0,
                        "step": 0.05,
                        "forceInput": True,
                    },
                ),
                "prompt_bevel_distance_delta": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.02,
                        "forceInput": True,
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "adjust_normals"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Adjusts tangent-space normal intensity and applies Substance Designer-style Bevel "
        "(Distance inward/outward, Round/Angular corners, Profile, Smoothing, Normal Intensity) "
        "while preserving flat-face micro-detail and +Z unit vectors. Exact pass-through at defaults."
    )

    def adjust_normals(
        self,
        image: torch.Tensor,
        strength: float = 1.0,
        bevel_distance: float = 0.0,
        bevel_corner_type: str = "Round",
        bevel_profile: str = "Linear",
        bevel_smoothing: float = 0.5,
        bevel_normal_intensity: float = 1.5,
        bevel_blend: float = 1.0,
        seamless: bool = True,
        flip_y: bool = False,
        renormalize: bool = True,
        height_map: torch.Tensor | None = None,
        prompt_strength_delta: float = 0.0,
        prompt_bevel_distance_delta: float = 0.0,
    ):
        eff_strength = _clamp(float(strength) + float(prompt_strength_delta), 0.0, 3.0)
        eff_bevel_distance = _clamp(float(bevel_distance) + float(prompt_bevel_distance_delta), -1.0, 1.0)
        eff_bevel_blend = _clamp(float(bevel_blend), 0.0, 1.0)
        do_bevel = abs(eff_bevel_distance) > _EPS and eff_bevel_blend > _EPS and float(bevel_normal_intensity) > _EPS

        if math.isclose(eff_strength, 1.0, abs_tol=1e-7) and not flip_y and not do_bevel:
            return (image.clone(),)

        rgb, alpha = _split_rgb_alpha(image)
        work = rgb.float()
        vec = work * 2.0 - 1.0

        # 1. Substance Designer-style Bevel from height_map (or FFT-integrated height fallback)
        if do_bevel:
            b, hh, ww = vec.shape[0], vec.shape[1], vec.shape[2]
            if height_map is not None:
                h_rgb, _ = _split_rgb_alpha(height_map)
                h_gray = torch.clamp(h_rgb.float().mean(dim=-1, keepdim=False), 0.0, 1.0).unsqueeze(1)
                if h_gray.shape[-2] != hh or h_gray.shape[-1] != ww:
                    h_gray = F.interpolate(h_gray, size=(hh, ww), mode="bilinear", align_corners=False)
                if h_gray.shape[0] != b:
                    h_gray = h_gray[:1].expand(b, 1, hh, ww)
                h_src = h_gray
            else:
                nx0 = vec[..., 0]
                ny0 = vec[..., 1]
                nz0 = torch.clamp(vec[..., 2], min=_EPS)
                h_src = _frankot_chellappa_height(nx0, ny0, nz0, seamless=seamless)

            h_bev_raw, diff_raw = _substance_bevel_height(
                h_src,
                distance=eff_bevel_distance,
                corner_type=bevel_corner_type,
                profile=bevel_profile,
                seamless=seamless,
            )

            eff_smooth = _clamp(float(bevel_smoothing), 0.0, 8.0)
            if eff_smooth > _EPS:
                h_bev = _gaussian_blur_hwc(
                    h_bev_raw.permute(0, 2, 3, 1).contiguous(),
                    eff_smooth,
                    seamless=seamless,
                ).permute(0, 3, 1, 2).contiguous()
            else:
                h_bev = h_bev_raw

            n_bev = _scharr_normal_from_height(
                h_bev, intensity=float(bevel_normal_intensity), seamless=seamless
            )

            # Soft zone mask isolates newly beveled edges while keeping flat-area micro-normals intact.
            h_span = torch.clamp(
                h_src.amax(dim=(-2, -1), keepdim=True) - h_src.amin(dim=(-2, -1), keepdim=True),
                min=0.15,
            )
            diff_blur = _gaussian_blur_hwc(
                diff_raw.permute(0, 2, 3, 1).contiguous(),
                max(1.0, min(hh, ww) / 512.0),
                seamless=seamless,
            ).permute(0, 3, 1, 2).contiguous()
            w_edge = torch.clamp(diff_blur / (h_span * 0.06), 0.0, 1.0) * eff_bevel_blend
            w_hwc = w_edge.permute(0, 2, 3, 1).contiguous()
            vec = F.normalize(vec * (1.0 - w_hwc) + n_bev * w_hwc, dim=-1, eps=1e-8)

        # 2. Scale XY slopes only, preserve +Z hemisphere, optionally flip Y (DirectX vs OpenGL)
        nx = vec[..., 0] * eff_strength
        ny = vec[..., 1] * (-eff_strength if flip_y else eff_strength)
        nz = torch.clamp(vec[..., 2], min=_EPS)

        out_vec = torch.stack((nx, ny, nz), dim=-1)
        if renormalize:
            out_vec = F.normalize(out_vec, dim=-1, eps=1e-8)

        out_rgb = torch.clamp((out_vec + 1.0) * 0.5, 0.0, 1.0).to(dtype=rgb.dtype)
        return (_rejoin_alpha(out_rgb, alpha),)


class TatamiHeightMapControl:
    """Height map midpoint, contrast, and intensity control (preserves float32 / 16-bit depth)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "intensity": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.01,
                        "tooltip": (
                            "Linear relief amplitude around midpoint. 0.0 flattens to midpoint; "
                            "1.0 preserves original amplitude; >1.0 amplifies elevation relief."
                        ),
                    },
                ),
                "contrast": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.1,
                        "max": 3.0,
                        "step": 0.01,
                        "tooltip": (
                            "Endpoint-preserving S-curve contrast around midpoint. Separates "
                            "peaks and crevices without clipping 0.0 or 1.0."
                        ),
                    },
                ),
                "midpoint": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": (
                            "Neutral elevation plane (maps input 0.5 -> midpoint via smooth "
                            "endpoint-preserving bias and serves as the contrast/intensity pivot)."
                        ),
                    },
                ),
                "invert": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Invert height (1.0 - h) for tools expecting recessed surfaces bright.",
                    },
                ),
            },
            "optional": {
                "prompt_intensity_delta": (
                    "FLOAT",
                    {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01, "forceInput": True},
                ),
                "prompt_contrast_delta": (
                    "FLOAT",
                    {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01, "forceInput": True},
                ),
                "prompt_midpoint_delta": (
                    "FLOAT",
                    {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.01, "forceInput": True},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "adjust_height"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Adjusts height map midpoint, S-curve contrast, and relief intensity while preserving "
        "full float32 precision for 16-bit grayscale PNG export. Exact pass-through at defaults."
    )

    def adjust_height(
        self,
        image: torch.Tensor,
        intensity: float = 1.0,
        contrast: float = 1.0,
        midpoint: float = 0.5,
        invert: bool = False,
        prompt_intensity_delta: float = 0.0,
        prompt_contrast_delta: float = 0.0,
        prompt_midpoint_delta: float = 0.0,
    ):
        eff_intensity = _clamp(float(intensity) + float(prompt_intensity_delta), 0.0, 4.0)
        eff_contrast = _clamp(float(contrast) + float(prompt_contrast_delta), 0.05, 4.0)
        eff_midpoint = _clamp(float(midpoint) + float(prompt_midpoint_delta), 0.0, 1.0)

        if (
            math.isclose(eff_intensity, 1.0, abs_tol=1e-7)
            and math.isclose(eff_contrast, 1.0, abs_tol=1e-7)
            and math.isclose(eff_midpoint, 0.5, abs_tol=1e-7)
            and not invert
        ):
            return (image.clone(),)

        rgb, alpha = _split_rgb_alpha(image)
        h = torch.clamp(rgb.float().mean(dim=-1, keepdim=True), 0.0, 1.0)
        if invert:
            h = 1.0 - h

        # 1. Midpoint remap (endpoint-preserving gamma bias: maps 0.5 -> eff_midpoint).
        if eff_midpoint <= 0.0:
            out = torch.zeros_like(h)
            out_rgb = out.repeat(1, 1, 1, 3).to(dtype=rgb.dtype)
            return (_rejoin_alpha(out_rgb, alpha),)
        if eff_midpoint >= 1.0:
            out = torch.ones_like(h)
            out_rgb = out.repeat(1, 1, 1, 3).to(dtype=rgb.dtype)
            return (_rejoin_alpha(out_rgb, alpha),)

        if not math.isclose(eff_midpoint, 0.5, abs_tol=1e-7):
            gamma = math.log(eff_midpoint) / math.log(0.5)
            h = torch.pow(torch.clamp(h, min=0.0, max=1.0), gamma)

        # 2. Contrast (endpoint-preserving signed power S-curve pivoted at eff_midpoint).
        if not math.isclose(eff_contrast, 1.0, abs_tol=1e-7):
            inv_c = 1.0 / eff_contrast
            m = eff_midpoint
            above = h >= m
            u_hi = torch.clamp((h - m) / max(1.0 - m, _EPS), 0.0, 1.0)
            u_lo = torch.clamp((m - h) / max(m, _EPS), 0.0, 1.0)
            h_hi = m + (1.0 - m) * torch.pow(u_hi, inv_c)
            h_lo = m - m * torch.pow(u_lo, inv_c)
            h = torch.where(above, h_hi, h_lo)

        # 3. Intensity (linear relief amplitude around eff_midpoint).
        if not math.isclose(eff_intensity, 1.0, abs_tol=1e-7):
            h = eff_midpoint + (h - eff_midpoint) * eff_intensity

        h = torch.clamp(h, 0.0, 1.0)
        out_rgb = h.repeat(1, 1, 1, 3).to(dtype=rgb.dtype)
        return (_rejoin_alpha(out_rgb, alpha),)


class TatamiRoughnessMapControl:
    """Roughness map contrast, intensity, and [min, max] range remapping clamped to [0, 1]."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "intensity": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.01,
                        "tooltip": (
                            "Roughness multiplier. >1.0 makes surfaces rougher/more matte; "
                            "<1.0 makes surfaces smoother/glossier; 1.0 preserves original values."
                        ),
                    },
                ),
                "contrast": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.01,
                        "tooltip": "Scales roughness variation around 0.5.",
                    },
                ),
                "min_roughness": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Output floor after remapping [0, 1] -> [min_roughness, max_roughness].",
                    },
                ),
                "max_roughness": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Output ceiling after remapping [0, 1] -> [min_roughness, max_roughness].",
                    },
                ),
            },
            "optional": {
                "prompt_intensity_delta": (
                    "FLOAT",
                    {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01, "forceInput": True},
                ),
                "prompt_contrast_delta": (
                    "FLOAT",
                    {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01, "forceInput": True},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "adjust_roughness"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Adjusts PBR roughness intensity, contrast, and valid output range while guaranteeing "
        "every value stays within [0.0, 1.0]. Preserves original roughness (clamped to [0, 1]) "
        "at default settings."
    )

    def adjust_roughness(
        self,
        image: torch.Tensor,
        intensity: float = 1.0,
        contrast: float = 1.0,
        min_roughness: float = 0.0,
        max_roughness: float = 1.0,
        prompt_intensity_delta: float = 0.0,
        prompt_contrast_delta: float = 0.0,
    ):
        eff_intensity = _clamp(float(intensity) + float(prompt_intensity_delta), 0.0, 4.0)
        eff_contrast = _clamp(float(contrast) + float(prompt_contrast_delta), 0.0, 4.0)
        lo = _clamp(min_roughness, 0.0, 1.0)
        hi = _clamp(max_roughness, 0.0, 1.0)
        if lo > hi:
            lo, hi = hi, lo

        if (
            math.isclose(eff_intensity, 1.0, abs_tol=1e-7)
            and math.isclose(eff_contrast, 1.0, abs_tol=1e-7)
            and math.isclose(lo, 0.0, abs_tol=1e-7)
            and math.isclose(hi, 1.0, abs_tol=1e-7)
        ):
            rgb, alpha = _split_rgb_alpha(image)
            return (_rejoin_alpha(torch.clamp(rgb, 0.0, 1.0), alpha),)

        rgb, alpha = _split_rgb_alpha(image)
        r = torch.clamp(rgb.float().mean(dim=-1, keepdim=True), 0.0, 1.0)

        if not math.isclose(eff_contrast, 1.0, abs_tol=1e-7):
            r = torch.clamp(0.5 + (r - 0.5) * eff_contrast, 0.0, 1.0)

        if not math.isclose(eff_intensity, 1.0, abs_tol=1e-7):
            r = torch.clamp(r * eff_intensity, 0.0, 1.0)

        if not (math.isclose(lo, 0.0, abs_tol=1e-7) and math.isclose(hi, 1.0, abs_tol=1e-7)):
            r = lo + r * (hi - lo)

        r = torch.clamp(r, 0.0, 1.0)
        out_rgb = r.repeat(1, 1, 1, 3).to(dtype=rgb.dtype)
        return (_rejoin_alpha(out_rgb, alpha),)


class TatamiStage1PromptRouter:
    """Lazy router blending Original Image <-> Prompt-Controlled Image via Qwen-Image-Edit-2509."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "prompt_vs_image": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": (
                            "0.0 = Original image only (Stage 1 bypassed). "
                            "0.01-0.65 = Image dominates, prompt edits surface/style. "
                            "0.66-0.99 = Balanced transition toward prompt. "
                            "1.0 = Prompt dominates, input image used as visual reference only."
                        ),
                    },
                ),
                "max_stage1_megapixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.25,
                        "max": 2.25,
                        "step": 0.25,
                        "tooltip": "Target working resolution in megapixels for Stage 1 (1.0 MP = 1024x1024, aligned to 16px).",
                    },
                ),
            },
            "optional": {
                "positive_with_ref": ("CONDITIONING", {"lazy": True}),
                "negative_with_ref": ("CONDITIONING", {"lazy": True}),
                "stage1_vae": ("VAE", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("BOOLEAN", "CONDITIONING", "CONDITIONING", "LATENT", "FLOAT", "STRING")
    RETURN_NAMES = ("run_stage1", "positive", "negative", "latent", "denoise", "stage1_status")
    FUNCTION = "route"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Routes Stage 1 Qwen-Image-Edit-2509 using a single prompt_vs_image slider (0.0-1.0). "
        "Lazily bypasses CLIP, VAE, and sampling when prompt is empty or prompt_vs_image is 0.0."
    )

    def check_lazy_status(
        self,
        image=None,
        prompt: str = "",
        prompt_vs_image: float = 0.0,
        max_stage1_megapixels: float = 1.0,
        positive_with_ref=_LAZY_UNSET,
        negative_with_ref=_LAZY_UNSET,
        stage1_vae=_LAZY_UNSET,
    ):
        if not (prompt or "").strip() or _clamp(float(prompt_vs_image), 0.0, 1.0) <= _EPS:
            return []
        needed = []
        if positive_with_ref is None:
            needed.append("positive_with_ref")
        if negative_with_ref is None:
            needed.append("negative_with_ref")
        if stage1_vae is None:
            needed.append("stage1_vae")
        return needed

    @staticmethod
    def _clone_cond(
        cond: list,
        start_p: float = 0.0,
        end_p: float = 1.0,
        strip_ref: bool = False,
    ) -> list:
        out = []
        for entry in cond:
            t, meta = entry[0], dict(entry[1])
            if strip_ref:
                meta.pop("reference_latents", None)
            meta["start_percent"] = float(start_p)
            meta["end_percent"] = float(end_p)
            out.append([t, meta])
        return out

    def route(
        self,
        image: torch.Tensor,
        prompt: str = "",
        prompt_vs_image: float = 0.0,
        max_stage1_megapixels: float = 1.0,
        positive_with_ref=_LAZY_UNSET,
        negative_with_ref=_LAZY_UNSET,
        stage1_vae=_LAZY_UNSET,
    ):
        text = (prompt or "").strip()
        eff_blend = _clamp(float(prompt_vs_image), 0.0, 1.0)
        b, h, w = image.shape[0], image.shape[1], image.shape[2]

        if (
            not text
            or eff_blend <= _EPS
            or positive_with_ref in (None, _LAZY_UNSET)
            or negative_with_ref in (None, _LAZY_UNSET)
            or stage1_vae in (None, _LAZY_UNSET)
        ):
            dummy_latent = {
                "samples": torch.zeros(
                    (b, 16, 1, max(1, h // 8), max(1, w // 8)),
                    dtype=torch.float32,
                )
            }
            return (False, [], [], dummy_latent, 0.0, "Stage 1 bypassed (original image passed unchanged).")

        # Encode latent matched cleanly to ~max_stage1_megapixels (multiple of 16 for Qwen 2x2 patchify)
        total_px = max(256 * 256, int(round(float(max_stage1_megapixels) * 1024.0 * 1024.0)))
        scale_by = math.sqrt(float(total_px) / float(max(1, h * w)))
        tw = max(16, int(round((w * scale_by) / 16.0)) * 16)
        th = max(16, int(round((h * scale_by) / 16.0)) * 16)

        rgb_bchw = image[..., :3].float().movedim(-1, 1)
        if th != h or tw != w:
            if scale_by < 1.0:
                rgb_bchw = F.interpolate(rgb_bchw, size=(th, tw), mode="area")
            else:
                rgb_bchw = torch.clamp(
                    F.interpolate(rgb_bchw, size=(th, tw), mode="bicubic", align_corners=False),
                    0.0,
                    1.0,
                )
        enc_hwc = rgb_bchw.movedim(1, -1).contiguous()
        latent = {"samples": stage1_vae.encode(enc_hwc)}

        # Single-slider blend curve:
        #   (0.0, 0.65] -> Image-dominant (full reference_latents + denoise 0.30..1.00)
        #   (0.65, 1.0) -> Transition (reference_latents gated [0..cutoff], VL-only [cutoff..1.0])
        #   [1.0]       -> Prompt-dominant (no reference_latents; VL vision reference only)
        if eff_blend <= 0.65:
            denoise = round(0.30 + (eff_blend / 0.65) * 0.70, 4)
            pos_out = self._clone_cond(positive_with_ref, 0.0, 1.0, strip_ref=False)
            neg_out = self._clone_cond(negative_with_ref, 0.0, 1.0, strip_ref=False)
            status = (
                f"Stage 1: Image-Dominant + Prompt Control "
                f"(strength={eff_blend:.2f}, denoise={denoise:.2f}, ref_latents=0%-100%)"
            )
        elif eff_blend < 1.0 - _EPS:
            denoise = 1.0
            cutoff = round(_clamp(1.0 - (eff_blend - 0.65) / 0.35, 0.01, 0.99), 4)
            nxt = min(1.0, round(cutoff + 1e-5, 5))
            pos_out = (
                self._clone_cond(positive_with_ref, 0.0, cutoff, strip_ref=False)
                + self._clone_cond(positive_with_ref, nxt, 1.0, strip_ref=True)
            )
            neg_out = (
                self._clone_cond(negative_with_ref, 0.0, cutoff, strip_ref=False)
                + self._clone_cond(negative_with_ref, nxt, 1.0, strip_ref=True)
            )
            status = (
                f"Stage 1: Balanced -> Prompt Transition "
                f"(strength={eff_blend:.2f}, denoise=1.00, ref_latents=0%-{int(round(cutoff * 100))}%)"
            )
        else:
            denoise = 1.0
            pos_out = self._clone_cond(positive_with_ref, 0.0, 1.0, strip_ref=True)
            neg_out = self._clone_cond(negative_with_ref, 0.0, 1.0, strip_ref=True)
            status = (
                "Stage 1: Prompt-Dominant + Image Visual Reference "
                "(strength=1.00, denoise=1.00, ref_latents=OFF)"
            )

        return (True, pos_out, neg_out, latent, float(denoise), status)


class TatamiLazyImageSwitch:
    """Lazy switch choosing original image or Stage 1 edited image without evaluating Stage 1 if bypassed."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "use_edited": ("BOOLEAN", {"default": False}),
                "original_image": ("IMAGE",),
                "match_original_size": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Keep False (recommended) to preserve Stage 1 native resolution; set True to match LoadImage dimensions.",
                    },
                ),
            },
            "optional": {
                "edited_image": ("IMAGE", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "select"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Passes original_image unchanged (without running Stage 1 sampler/VAE) when use_edited is False, "
        "or forwards edited_image into Tatami Stage 2 when use_edited is True."
    )

    def check_lazy_status(
        self,
        use_edited: bool,
        original_image=None,
        match_original_size: bool = False,
        edited_image=_LAZY_UNSET,
    ):
        if use_edited and edited_image is None:
            return ["edited_image"]
        return []

    def select(
        self,
        use_edited: bool,
        original_image: torch.Tensor,
        match_original_size: bool = False,
        edited_image=_LAZY_UNSET,
    ):
        if not use_edited or edited_image in (None, _LAZY_UNSET):
            return (original_image,)

        out = edited_image
        if match_original_size and (
            out.shape[1] != original_image.shape[1] or out.shape[2] != original_image.shape[2]
        ):
            th, tw = original_image.shape[1], original_image.shape[2]
            bchw = out[..., :3].float().movedim(-1, 1)
            resized = torch.clamp(
                F.interpolate(bchw, size=(th, tw), mode="bicubic", align_corners=False),
                0.0,
                1.0,
            ).movedim(1, -1).to(dtype=out.dtype)
            out = resized
        return (out,)


NODE_CLASS_MAPPINGS = {
    "TatamiMaterialPromptBridge": TatamiMaterialPromptBridge,
    "TatamiStage1PromptRouter": TatamiStage1PromptRouter,
    "TatamiLazyImageSwitch": TatamiLazyImageSwitch,
    "TatamiBaseColorControl": TatamiBaseColorControl,
    "TatamiNormalMapControl": TatamiNormalMapControl,
    "TatamiHeightMapControl": TatamiHeightMapControl,
    "TatamiRoughnessMapControl": TatamiRoughnessMapControl,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TatamiMaterialPromptBridge": "Tatami Material Prompt & Blend (Optional)",
    "TatamiStage1PromptRouter": "Tatami Stage 1 Prompt Router",
    "TatamiLazyImageSwitch": "Tatami Lazy Image Switch",
    "TatamiBaseColorControl": "Tatami Base Color Control",
    "TatamiNormalMapControl": "Tatami Normal Map Control",
    "TatamiHeightMapControl": "Tatami Height Map Control",
    "TatamiRoughnessMapControl": "Tatami Roughness Map Control",
}
