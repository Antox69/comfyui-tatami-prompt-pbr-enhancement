import os
import re
import numpy as np
from PIL import Image
import folder_paths


_SUPPORTED_FORMATS = ["png", "jpg", "webp", "tiff", "tga", "bmp", "exr"]


def _sanitize_name(name: str, fallback: str = "texture") -> str:
    """Remove filesystem-unsafe characters from the texture base name."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    return cleaned or fallback


def _resolve_output_dir(save_path: str) -> str:
    """Resolve save_path to an absolute directory, creating it if needed.

    - Empty string -> ComfyUI default output directory.
    - Relative path -> subfolder inside ComfyUI's output directory.
    - Absolute path (or ~ / env var path) -> used directly as download path.
    """
    raw = save_path.strip().strip('"').strip("'")
    if not raw:
        out_dir = folder_paths.get_output_directory()
    else:
        expanded = os.path.expandvars(os.path.expanduser(raw))
        if os.path.isabs(expanded):
            out_dir = expanded
        else:
            out_dir = os.path.join(folder_paths.get_output_directory(), expanded)

    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


_UNREAL_PACK_PRESETS = ["none", "ORM", "RMA", "MRA"]


def _next_run_number(dirs: list[str], prefix: str) -> int:
    """Return the next sequential run number (1, 2, 3, ...) across target directories.

    Uses a shared counter per texture prefix so all maps generated in the same run
    receive the same number (e.g. tatami_basecolor_1.png, tatami_orm_1.png, ...).
    """
    pattern = re.compile(
        rf"^{re.escape(prefix)}_(?:basecolor|normal|roughness|ao|height|source|orm|rma|mra)(?:_\d{{4}})?_(\d+)\.[^.]+$"
    )
    highest = 0
    seen_dirs = set()
    for d in dirs:
        if not d or d in seen_dirs or not os.path.isdir(d):
            continue
        seen_dirs.add(d)
        try:
            for entry in os.listdir(d):
                match = pattern.match(entry)
                if match:
                    num = int(match.group(1))
                    if num > highest:
                        highest = num
        except OSError:
            continue
    return highest + 1


def _to_grayscale_2d(frame: np.ndarray | None, target_hw: tuple[int, int], fill_value: float = 0.0) -> np.ndarray:
    """Extract [H, W] float32 channel in [0, 1], resizing to target_hw if needed."""
    h, w = target_hw
    if frame is None:
        return np.full((h, w), float(np.clip(fill_value, 0.0, 1.0)), dtype=np.float32)
    arr = frame
    if arr.ndim == 3:
        ch = arr[..., :3].mean(axis=-1) if arr.shape[-1] >= 3 else arr[..., 0]
    else:
        ch = arr
    ch = np.clip(ch.astype(np.float32), 0.0, 1.0)
    if ch.shape[0] != h or ch.shape[1] != w:
        pil = Image.fromarray((ch * 255.0).round().astype(np.uint8), mode="L").resize((w, h), Image.BILINEAR)
        ch = np.asarray(pil, dtype=np.float32) / 255.0
    return ch


def _pack_unreal_frame(
    preset: str,
    ao_frame: np.ndarray | None,
    rough_frame: np.ndarray | None,
    metal_frame: np.ndarray | None,
    metallic_value: float,
) -> np.ndarray | None:
    """Pack AO, Roughness, and Metallic into Unreal RGB map (ORM / RMA / MRA)."""
    ref = next((f for f in (rough_frame, ao_frame, metal_frame) if f is not None), None)
    if ref is None:
        return None
    hw = (ref.shape[0], ref.shape[1])
    ao_c = _to_grayscale_2d(ao_frame, hw, fill_value=1.0)
    r_c = _to_grayscale_2d(rough_frame, hw, fill_value=0.5)
    m_c = _to_grayscale_2d(metal_frame, hw, fill_value=metallic_value)

    if preset == "ORM":
        return np.stack((ao_c, r_c, m_c), axis=-1)
    if preset == "RMA":
        return np.stack((r_c, m_c, ao_c), axis=-1)
    if preset == "MRA":
        return np.stack((m_c, r_c, ao_c), axis=-1)
    return None


def _tensor_frame_to_numpy(frame) -> np.ndarray:
    """Convert a single [H, W, C] torch tensor frame to float32 numpy array in [0, 1]."""
    arr = frame.detach().cpu().float().numpy()
    return np.clip(arr, 0.0, 1.0)


def _numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert a float32 [H, W, C] numpy array in [0, 1] to a uint8 PIL Image."""
    uint8_arr = (arr * 255.0).round().astype(np.uint8)
    if uint8_arr.ndim == 3 and uint8_arr.shape[2] == 1:
        uint8_arr = uint8_arr[:, :, 0]
    return Image.fromarray(uint8_arr)


def _save_image_frame(arr: np.ndarray, filepath: str, fmt: str, pil_img=None) -> None:
    """Save a float32 [H, W, C] image array (in [0, 1]) in the requested format."""
    if fmt == "exr":
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "Saving EXR requires OpenCV (opencv-python) with OpenEXR support."
            ) from exc

        exr_arr = arr.astype(np.float32)
        if exr_arr.ndim == 3 and exr_arr.shape[2] == 4:
            exr_arr = cv2.cvtColor(exr_arr, cv2.COLOR_RGBA2BGRA)
        elif exr_arr.ndim == 3 and exr_arr.shape[2] == 3:
            exr_arr = cv2.cvtColor(exr_arr, cv2.COLOR_RGB2BGR)

        if not cv2.imwrite(filepath, exr_arr):
            raise RuntimeError(f"OpenCV failed to write EXR file: {filepath}")
        return

    img = pil_img if pil_img is not None else _numpy_to_pil(arr)

    if fmt == "jpg":
        save_img = img.convert("RGB") if img.mode in ("RGBA", "LA", "P") else img
        save_img.save(filepath, format="JPEG", quality=95)
    elif fmt == "png":
        img.save(filepath, format="PNG", compress_level=4)
    elif fmt == "webp":
        # Lossless preserves PBR data (normal, roughness, height, AO) without artifacts.
        img.save(filepath, format="WEBP", lossless=True)
    elif fmt == "tiff":
        img.save(filepath, format="TIFF")
    elif fmt == "tga":
        img.save(filepath, format="TGA")
    elif fmt == "bmp":
        save_img = img.convert("RGB") if img.mode == "RGBA" else img
        save_img.save(filepath, format="BMP")
    else:
        raise ValueError(f"Unsupported format: {fmt}")


def _save_temp_preview(
    img: Image.Image,
    temp_dir: str,
    prefix: str,
    map_name: str,
    batch_size: int,
    idx: int,
    run_number: int,
) -> dict:
    """Save an individual full-resolution PNG preview in ComfyUI's temp folder."""
    if batch_size == 1:
        filename = f"{prefix}_{map_name}_{run_number}.png"
    else:
        filename = f"{prefix}_{map_name}_{idx + 1:04d}_{run_number}.png"

    filepath = os.path.join(temp_dir, filename)
    img.save(filepath, format="PNG", compress_level=1)
    return {
        "filename": filename,
        "subfolder": "",
        "type": "temp",
    }


class PBRMapSaver:
    """Save connected PBR texture maps to disk with per-map toggles and a custom save path."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "format": (_SUPPORTED_FORMATS, {"default": "png"}),
                "texture_name": ("STRING", {"default": "tatami", "multiline": False}),
                "save_basecolor": ("BOOLEAN", {"default": True}),
                "save_normal": ("BOOLEAN", {"default": True}),
                "save_roughness": ("BOOLEAN", {"default": True}),
                "save_ao": ("BOOLEAN", {"default": True}),
                "save_height": ("BOOLEAN", {"default": True}),
                "save_source": ("BOOLEAN", {"default": False}),
                "unreal_pack_preset": (
                    _UNREAL_PACK_PRESETS,
                    {
                        "default": "ORM",
                        "tooltip": (
                            "Unreal Engine channel-packed texture preset: "
                            "ORM (R=AO, G=Roughness, B=Metallic), "
                            "RMA (R=Roughness, G=Metallic, B=AO), "
                            "MRA (R=Metallic, G=Roughness, B=AO), or none."
                        ),
                    },
                ),
                "metallic_value": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Constant Metallic fallback (0.0 = dielectric, 1.0 = metal) when no Metallic map is connected.",
                    },
                ),
                "save_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "placeholder": "Download / output folder path (empty = ComfyUI output)",
                    },
                ),
            },
            "optional": {
                "basecolor": ("IMAGE",),
                "normal": ("IMAGE",),
                "roughness": ("IMAGE",),
                "ao": ("IMAGE",),
                "height": ("IMAGE",),
                "source": ("IMAGE",),
                "metallic": ("IMAGE",),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_maps"
    OUTPUT_NODE = True
    CATEGORY = "image/pbr"

    def save_maps(
        self,
        format: str,
        texture_name: str,
        save_basecolor: bool,
        save_normal: bool,
        save_roughness: bool,
        save_ao: bool,
        save_height: bool,
        save_source: bool,
        unreal_pack_preset: str = "ORM",
        metallic_value: float = 0.0,
        save_path: str = "",
        basecolor=None,
        normal=None,
        roughness=None,
        ao=None,
        height=None,
        source=None,
        metallic=None,
    ):
        prefix = _sanitize_name(texture_name)
        fmt = format.lower().strip()
        if fmt == "jpeg":
            fmt = "jpg"
        preset = str(unreal_pack_preset or "none").strip().upper()
        if preset not in ("ORM", "RMA", "MRA"):
            preset = "none"

        maps = (
            ("basecolor", basecolor, save_basecolor),
            ("normal", normal, save_normal),
            ("roughness", roughness, save_roughness),
            ("ao", ao, save_ao),
            ("height", height, save_height),
            ("source", source, save_source),
        )

        want_packed = preset != "none" and any(
            m is not None and int(m.shape[0]) > 0 for m in (ao, roughness, metallic)
        )
        has_any_map = want_packed or any(
            img is not None and int(img.shape[0]) > 0 for _, img, _ in maps
        )
        has_enabled_map = want_packed or any(
            img is not None and enabled and int(img.shape[0]) > 0
            for _, img, enabled in maps
        )

        output_dir = None
        temp_dir = None
        run_number = None
        if has_any_map:
            temp_dir = folder_paths.get_temp_directory()
            os.makedirs(temp_dir, exist_ok=True)
            if has_enabled_map:
                output_dir = _resolve_output_dir(save_path)
            scan_dirs = [temp_dir]
            if output_dir is not None:
                scan_dirs.append(output_dir)
            run_number = _next_run_number(scan_dirs, prefix)

        saved_files = []
        ui_images = []

        for map_name, image_batch, enabled in maps:
            if image_batch is None:
                continue

            batch_size = int(image_batch.shape[0])
            if batch_size <= 0:
                continue

            for idx in range(batch_size):
                frame = _tensor_frame_to_numpy(image_batch[idx])
                pil_img = _numpy_to_pil(frame)
                ui_images.append(
                    _save_temp_preview(
                        pil_img, temp_dir, prefix, map_name, batch_size, idx, run_number
                    )
                )

                if not enabled:
                    continue

                if batch_size == 1:
                    filename = f"{prefix}_{map_name}_{run_number}.{fmt}"
                else:
                    filename = f"{prefix}_{map_name}_{idx + 1:04d}_{run_number}.{fmt}"

                filepath = os.path.join(output_dir, filename)
                _save_image_frame(frame, filepath, fmt, pil_img=pil_img)
                saved_files.append(filepath)

        # Save Unreal Engine channel-packed texture (ORM / RMA / MRA)
        if want_packed:
            batch_counts = [
                int(m.shape[0]) for m in (ao, roughness, metallic) if m is not None and int(m.shape[0]) > 0
            ]
            pack_batch = max(batch_counts)
            pack_name = preset.lower()
            for idx in range(pack_batch):
                ao_f = (
                    _tensor_frame_to_numpy(ao[min(idx, int(ao.shape[0]) - 1)])
                    if (ao is not None and int(ao.shape[0]) > 0)
                    else None
                )
                r_f = (
                    _tensor_frame_to_numpy(roughness[min(idx, int(roughness.shape[0]) - 1)])
                    if (roughness is not None and int(roughness.shape[0]) > 0)
                    else None
                )
                m_f = (
                    _tensor_frame_to_numpy(metallic[min(idx, int(metallic.shape[0]) - 1)])
                    if (metallic is not None and int(metallic.shape[0]) > 0)
                    else None
                )
                packed = _pack_unreal_frame(preset, ao_f, r_f, m_f, float(metallic_value))
                if packed is None:
                    continue
                pil_pack = _numpy_to_pil(packed)
                ui_images.append(
                    _save_temp_preview(
                        pil_pack, temp_dir, prefix, pack_name, pack_batch, idx, run_number
                    )
                )
                if pack_batch == 1:
                    filename = f"{prefix}_{pack_name}_{run_number}.{fmt}"
                else:
                    filename = f"{prefix}_{pack_name}_{idx + 1:04d}_{run_number}.{fmt}"
                filepath = os.path.join(output_dir, filename)
                _save_image_frame(packed, filepath, fmt, pil_img=pil_pack)
                saved_files.append(filepath)

        if saved_files:
            print(f"[PBR Map Saver] Saved {len(saved_files)} file(s) to {output_dir}:")
            for path in saved_files:
                print(f"  - {path}")
        else:
            print("[PBR Map Saver] No maps saved (none enabled or connected).")

        return {"ui": {"images": ui_images}}


NODE_CLASS_MAPPINGS = {
    "PBRMapSaver": PBRMapSaver,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PBRMapSaver": "PBR Map Saver",
}
