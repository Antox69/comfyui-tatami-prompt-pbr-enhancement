"""Custom ComfyUI nodes for enhancing the official Comfy Tatami i2mat workflow.

Provides:
- TatamiMaterialPromptBridge: Safe, optional material prompt parser that maps
  parameterizable PBR instructions to deterministic map-control deltas while
  explicitly reporting additive/generative edits that require an upstream
  image-edit pass (because Tatami's rank-128 LoRAs use frozen Marigold V2
  conditioning embeddings and single-step img_to_img_velocity sampling).
- TatamiNormalMapControl: Physically valid tangent-space normal map strength
  adjustment (scales XY only, preserves +Z hemisphere, renormalizes to unit
  length, optional OpenGL/DirectX Y-flip).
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
        "height_intensity": 0.0,
        "height_contrast": 0.0,
        "height_midpoint": 0.0,
        "roughness_intensity": 0.0,
        "roughness_contrast": 0.0,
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
        elif smooth_word:
            d = -0.20 * scale
            deltas["roughness_intensity"] += d
            applied.append(f"'{clause}' -> roughness_intensity {d:+.2f}")
            matched_any = True

        # --- Additive / generative surface features (cannot be synthesized by Tatami) ---
        is_additive = bool(
            re.search(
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
            re.search(
                r"\b(enhance|emphasize|emphasise|accentuate|sharpen|boost|stronger|deeper|deepen|crisper|pronounced|bring\s+out)\b",
                low,
            )
            and re.search(
                r"\b(scratch(?:es)?|chipped|chips?|edges?|cracks?|crevices?|pores?|micro[- ]?detail|surface\s+detail|relief|grooves?|pits?|pitting|grain|bumps?|bevels?)\b",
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
        if re.search(r"\bnormals?\b", low):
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
    deltas["height_intensity"] = round(_clamp(deltas["height_intensity"], -0.8, 1.5), 4)
    deltas["height_contrast"] = round(_clamp(deltas["height_contrast"], -0.8, 1.5), 4)
    deltas["height_midpoint"] = round(_clamp(deltas["height_midpoint"], -0.4, 0.4), 4)
    deltas["roughness_intensity"] = round(_clamp(deltas["roughness_intensity"], -0.8, 1.5), 4)
    deltas["roughness_contrast"] = round(_clamp(deltas["roughness_contrast"], -0.8, 1.5), 4)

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

    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = (
        "normal_strength_delta",
        "height_intensity_delta",
        "height_contrast_delta",
        "height_midpoint_delta",
        "roughness_intensity_delta",
        "roughness_contrast_delta",
        "prompt_status",
    )
    FUNCTION = "parse_prompt"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Optional material prompt input for Comfy Tatami. Preserves trained Marigold V2 "
        "conditioning verbatim, translates PBR directives into safe map-control deltas, "
        "and reports generative edits requiring an upstream image-edit pre-pass."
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
        )


class TatamiNormalMapControl:
    """Tangent-space normal map strength adjustment with unit-length renormalization."""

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
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "adjust_normals"
    CATEGORY = "image/tatami"
    DESCRIPTION = (
        "Adjusts tangent-space normal map intensity by scaling XY vectors and renormalizing "
        "onto the positive-Z unit hemisphere. Exact pass-through at strength=1.0, flip_y=False."
    )

    def adjust_normals(
        self,
        image: torch.Tensor,
        strength: float = 1.0,
        flip_y: bool = False,
        renormalize: bool = True,
        prompt_strength_delta: float = 0.0,
    ):
        eff_strength = _clamp(float(strength) + float(prompt_strength_delta), 0.0, 3.0)
        if math.isclose(eff_strength, 1.0, abs_tol=1e-7) and not flip_y:
            return (image.clone(),)

        rgb, alpha = _split_rgb_alpha(image)
        work = rgb.float()
        vec = work * 2.0 - 1.0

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
    "TatamiNormalMapControl": TatamiNormalMapControl,
    "TatamiHeightMapControl": TatamiHeightMapControl,
    "TatamiRoughnessMapControl": TatamiRoughnessMapControl,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TatamiMaterialPromptBridge": "Tatami Material Prompt (Optional)",
    "TatamiNormalMapControl": "Tatami Normal Map Control",
    "TatamiHeightMapControl": "Tatami Height Map Control",
    "TatamiRoughnessMapControl": "Tatami Roughness Map Control",
}
