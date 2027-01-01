"""Custom ComfyUI nodes for enhancing the official Comfy Tatami i2mat workflow.

Provides:
- TatamiMaterialPromptBridge: Safe, optional material prompt parser that maps
  parameterizable PBR instructions (including basecolor hue/saturation/tint and
  normal bevel) to deterministic map-control deltas while explicitly reporting
  additive/generative edits that require an upstream image-edit pass (because
  Tatami's rank-128 LoRAs use frozen Marigold V2 conditioning embeddings and
  single-step img_to_img_velocity sampling).
- TatamiBaseColorControl: Base color hue shift, saturation, brightness, contrast,
  and multiply-blended tint control with strict [0.0, 1.0] clamping.
- TatamiNormalMapControl: Physically valid tangent-space normal map strength
  and vector-space bevel/edge-softening adjustment (scales XY only, preserves
  +Z hemisphere, renormalizes to unit length, optional OpenGL/DirectX Y-flip,
  circular padding for seamless tiling).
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
_NEGATION_RE = re.compile(
    r"\b(do\s+not|don't|dont|no|not|never|avoid|without|keep\s+from|prevent)\b"
)
_CLAUSE_SPLIT_RE = re.compile(r"[,;\n]+|\band\b|\bbut\b", re.IGNORECASE)

_NAMED_COLORS: dict[str, str] = {
    "warm": "#FFB878",
    "cool": "#8CB8FF",
    "cold": "#8CB8FF",
    "red": "#E04848",
    "crimson": "#B82838",
    "rust": "#A8502C",
    "orange": "#F08A38",
    "amber": "#E8A438",
    "gold": "#E6B848",
    "golden": "#E6B848",
    "yellow": "#EED858",
    "green": "#58A858",
    "moss": "#6A8A48",
    "mossy": "#6A8A48",
    "olive": "#808A44",
    "teal": "#3C9898",
    "cyan": "#48C8D8",
    "blue": "#4880D8",
    "navy": "#304888",
    "purple": "#8858C8",
    "violet": "#8858C8",
    "pink": "#E080A8",
    "brown": "#8C603C",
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


def _parse_material_prompt(prompt: str, influence: float) -> dict:
    """Parse optional material prompt into deterministic PBR deltas + status report.

    Deliberately conservative:
    - Negated clauses are skipped rather than inverted unpredictably.
    - Preservation directives (e.g. "preserve existing cracks") do not distort maps.
    - Additive/generative requests (e.g. "add subtle pores") are explicitly flagged
      as unfulfilled by post-processing / frozen Tatami conditioning.
    """
    deltas = {
        "normal_strength": 0.0,
        "normal_bevel_radius": 0.0,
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

        # --- Base Color: Tint directives ---
        if "tint" in low or re.search(r"\b(warm|cool|sepia|rust|mossy|golden|amber)\s+(?:color|tone|cast|basecolor|albedo)\b", low):
            hex_m = _HEX_COLOR_RE.search(clause)
            name_m = _COLOR_NAME_RE.search(low)
            if hex_m:
                deltas["basecolor_tint_color"] = hex_m.group(0).upper()
                dt = 0.35 * scale
                deltas["basecolor_tint_strength"] += dt
                applied.append(
                    f"'{clause}' -> basecolor_tint {deltas['basecolor_tint_color']} (+{dt:.2f})"
                )
                matched_any = True
            elif name_m:
                cname = name_m.group(1)
                deltas["basecolor_tint_color"] = _NAMED_COLORS[cname]
                dt = 0.35 * scale
                deltas["basecolor_tint_strength"] += dt
                applied.append(
                    f"'{clause}' -> basecolor_tint {cname} ({deltas['basecolor_tint_color']}, +{dt:.2f})"
                )
                matched_any = True

        # --- Normal: Bevel / edge-softening directives ---
        bevel_word = bool(
            re.search(
                r"\b(bevel|bevels|beveled|bevelled|chamfer|chamfered|round(?:ed)?\s+edges?|soften\s+edges?|smooth\s+edges?)\b",
                low,
            )
        )
        if bevel_word:
            px_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:px|pixels?)?\b", low)
            if dec_word:
                db = -1.5 * scale
            elif px_m:
                db = float(px_m.group(1)) * influence
            else:
                db = 2.0 * scale
            deltas["normal_bevel_radius"] += db
            applied.append(f"'{clause}' -> normal_bevel_radius {db:+.2f} px")
            matched_any = True

        # --- Additive / generative surface features (cannot be synthesized by Tatami) ---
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
    deltas["normal_bevel_radius"] = round(_clamp(deltas["normal_bevel_radius"], -6.0, 12.0), 4)
    deltas["height_intensity"] = round(_clamp(deltas["height_intensity"], -0.8, 1.5), 4)
    deltas["height_contrast"] = round(_clamp(deltas["height_contrast"], -0.8, 1.5), 4)
    deltas["height_midpoint"] = round(_clamp(deltas["height_midpoint"], -0.4, 0.4), 4)
    deltas["roughness_intensity"] = round(_clamp(deltas["roughness_intensity"], -0.8, 1.5), 4)
    deltas["roughness_contrast"] = round(_clamp(deltas["roughness_contrast"], -0.8, 1.5), 4)
    deltas["basecolor_hue"] = round(_clamp(deltas["basecolor_hue"], -180.0, 180.0), 4)
    deltas["basecolor_saturation"] = round(_clamp(deltas["basecolor_saturation"], -1.0, 2.0), 4)
    deltas["basecolor_tint_strength"] = round(_clamp(deltas["basecolor_tint_strength"], 0.0, 1.0), 4)

    lines = ["Tatami Material Prompt Report (PBR-directive mode; trained conditioning preserved):"]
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
            "Not synthesized (Tatami uses frozen Marigold V2 conditioning & single-step "
            "velocity LoRAs; use an optional upstream Qwen-Image-Edit-2509 pass on the input "
            "image to generate new features):"
        )
        lines.extend(f"  - '{item}'" for item in unsupported)
    if not (applied or preserved or skipped_negated or unsupported):
        lines.append("  No actionable clauses parsed — using original Tatami defaults.")

    return {"deltas": deltas, "report": "\n".join(lines)}


class TatamiMaterialPromptBridge:
    """Optional text prompt bridge compatible with frozen Comfy Tatami conditioning.

    Does NOT replace or corrupt Tatami's static marigold_v2_*_conditioning.safetensors
    embeddings. Maps parameterizable PBR instructions to deterministic control deltas
    and transparently reports generative/additive instructions that require an upstream
    image-edit pass.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "apply_pbr_directives": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "When enabled and prompt is non-empty, maps parameterizable PBR "
                            "directives (e.g. 'increase surface roughness', 'enhance fine scratches') "
                            "to deterministic slider deltas. Empty prompt always produces zero deltas."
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
        "normal_bevel_radius_delta",
    )
    FUNCTION = "parse_prompt"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Optional material prompt input for Comfy Tatami. Preserves trained Marigold V2 "
        "conditioning verbatim, translates PBR directives (including basecolor hue/sat/tint "
        "and normal bevel) into safe map-control deltas, and reports generative edits requiring "
        "an upstream image-edit pre-pass."
    )

    def parse_prompt(
        self,
        prompt: str = "",
        apply_pbr_directives: bool = True,
        prompt_influence: float = 1.0,
    ):
        text = (prompt or "").strip()
        if not text:
            return (
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                "No prompt provided — using original Tatami defaults (zero delta).",
                0.0,
                0.0,
                "",
                0.0,
                0.0,
            )
        if not apply_pbr_directives or prompt_influence == 0.0:
            return (
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                "Prompt directives disabled (apply_pbr_directives=False or influence=0) — "
                "using original Tatami defaults (zero delta).",
                0.0,
                0.0,
                "",
                0.0,
                0.0,
            )

        parsed = _parse_material_prompt(text, float(prompt_influence))
        d = parsed["deltas"]
        return (
            d["normal_strength"],
            d["height_intensity"],
            d["height_contrast"],
            d["height_midpoint"],
            d["roughness_intensity"],
            d["roughness_contrast"],
            parsed["report"],
            d["basecolor_hue"],
            d["basecolor_saturation"],
            d["basecolor_tint_color"],
            d["basecolor_tint_strength"],
            d["normal_bevel_radius"],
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
                        "tooltip": "Tint hex (#RRGGBB / #RGB) or color name (e.g. warm, cool, red, gold, rust, moss).",
                    },
                ),
                "tint_strength": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Multiply-blended tint strength (0.0 = off, 1.0 = full tint preserving shading).",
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
        "Adjusts PBR base color hue, saturation, brightness, contrast, and multiply-blended tint "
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

        # 3. Multiply-blended tint (preserves surface shading & crevice contrast)
        if not is_identity_tint and tint_rgb_tuple is not None:
            tint_t = torch.tensor(tint_rgb_tuple, device=work.device, dtype=work.dtype).view(1, 1, 1, 3)
            tinted = work * tint_t
            work = work * (1.0 - eff_tint_strength) + tinted * eff_tint_strength

        out_rgb = torch.clamp(work, 0.0, 1.0).to(dtype=rgb.dtype)
        return (_rejoin_alpha(out_rgb, alpha),)


class TatamiNormalMapControl:
    """Tangent-space normal map strength and bevel/edge-softening adjustment."""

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
                            "normal map. Practical range: 0.5-2.0. Scales XY slopes only and "
                            "renormalizes to unit length."
                        ),
                    },
                ),
                "bevel_radius": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 12.0,
                        "step": 0.25,
                        "tooltip": (
                            "Vector-space bevel/edge-softening radius in pixels. 0.0 disables "
                            "beveling (exact original). Higher values round sharp edges into bevels."
                        ),
                    },
                ),
                "bevel_strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Blend between original normals (0.0) and beveled normals (1.0).",
                    },
                ),
                "seamless": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Use circular padding during bevel smoothing so tile borders stay seamless.",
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
                "prompt_bevel_radius_delta": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -12.0,
                        "max": 12.0,
                        "step": 0.25,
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
        "Adjusts tangent-space normal map intensity and vector-space bevel/edge-softening "
        "while renormalizing onto the positive-Z unit hemisphere. Exact pass-through at defaults."
    )

    def adjust_normals(
        self,
        image: torch.Tensor,
        strength: float = 1.0,
        bevel_radius: float = 0.0,
        bevel_strength: float = 1.0,
        seamless: bool = True,
        flip_y: bool = False,
        renormalize: bool = True,
        prompt_strength_delta: float = 0.0,
        prompt_bevel_radius_delta: float = 0.0,
    ):
        eff_strength = _clamp(float(strength) + float(prompt_strength_delta), 0.0, 3.0)
        eff_bevel_radius = _clamp(float(bevel_radius) + float(prompt_bevel_radius_delta), 0.0, 24.0)
        eff_bevel_strength = _clamp(float(bevel_strength), 0.0, 1.0)
        do_bevel = eff_bevel_radius > _EPS and eff_bevel_strength > _EPS

        if math.isclose(eff_strength, 1.0, abs_tol=1e-7) and not flip_y and not do_bevel:
            return (image.clone(),)

        rgb, alpha = _split_rgb_alpha(image)
        work = rgb.float()
        vec = work * 2.0 - 1.0

        # 1. Optional vector-space bevel smoothing (rounds sharp transitions before scaling/renormalizing)
        if do_bevel:
            blurred = _gaussian_blur_hwc(vec, eff_bevel_radius, seamless=seamless)
            vec = vec * (1.0 - eff_bevel_strength) + blurred * eff_bevel_strength

        # 2. Scale XY slopes only, preserve +Z hemisphere, optionally flip Y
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


NODE_CLASS_MAPPINGS = {
    "TatamiMaterialPromptBridge": TatamiMaterialPromptBridge,
    "TatamiBaseColorControl": TatamiBaseColorControl,
    "TatamiNormalMapControl": TatamiNormalMapControl,
    "TatamiHeightMapControl": TatamiHeightMapControl,
    "TatamiRoughnessMapControl": TatamiRoughnessMapControl,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TatamiMaterialPromptBridge": "Tatami Material Prompt (Optional)",
    "TatamiBaseColorControl": "Tatami Base Color Control",
    "TatamiNormalMapControl": "Tatami Normal Map Control",
    "TatamiHeightMapControl": "Tatami Height Map Control",
    "TatamiRoughnessMapControl": "Tatami Roughness Map Control",
}
