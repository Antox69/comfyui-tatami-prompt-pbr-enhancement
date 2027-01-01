import { app } from "../../scripts/app.js";

const CONTROL_DEFAULTS = {
  TatamiMaterialPromptBridge: {
    prompt: "",
    prompt_vs_image: 0.0,
    apply_pbr_directives: true,
    prompt_influence: 1.0,
  },
  TatamiStage1PromptRouter: {
    prompt: "",
    prompt_vs_image: 0.0,
    max_stage1_megapixels: 1.0,
  },
  TatamiLazyImageSwitch: {
    use_edited: false,
    match_original_size: false,
  },
  TatamiBaseColorControl: {
    hue_shift: 0.0,
    saturation: 1.0,
    brightness: 1.0,
    contrast: 1.0,
    tint_color: "#FFFFFF",
    tint_strength: 0.0,
    tint_mode: "colorize",
  },
  TatamiNormalMapControl: {
    strength: 1.0,
    bevel_distance: 0.0,
    bevel_corner_type: "Round",
    bevel_profile: "Linear",
    bevel_smoothing: 0.5,
    bevel_normal_intensity: 1.5,
    bevel_blend: 1.0,
    seamless: true,
    flip_y: true, // Unreal Engine DirectX (-Y) default
    renormalize: true,
  },
  TatamiHeightMapControl: {
    intensity: 1.0,
    contrast: 1.0,
    midpoint: 0.5,
    invert: false,
  },
  TatamiRoughnessMapControl: {
    intensity: 1.0,
    contrast: 1.0,
    min_roughness: 0.0,
    max_roughness: 1.0,
  },
  TatamiWeatheringControl: {
    dirt_strength: 0.0,
    dust_strength: 0.0,
    crack_strength: 0.0,
    crack_scale: 5.0,
    seed: 42,
    seamless: true,
    normal_is_directx: true, // Unreal Engine DirectX (-Y) default
  },
};

function stripPackBadge(node) {
  // Remove automatic source-pack pill badges rendered above Tatami nodes
  if (Array.isArray(node.badges) && node.badges.length > 0) {
    node.badges = node.badges.filter((badge) => {
      try {
        const b = typeof badge === "function" ? badge() : badge;
        const txt = String(b?.text ?? "").toLowerCase();
        return !txt.includes("tatami") && !txt.includes("pbr-enhancement");
      } catch {
        return true;
      }
    });
  }
}

function resetNodeWidgets(node, defaults) {
  if (!Array.isArray(node.widgets)) return;
  for (const w of node.widgets) {
    if (!w || w.name === "↺ Reset Defaults") continue;
    if (Object.prototype.hasOwnProperty.call(defaults, w.name)) {
      w.value = defaults[w.name];
      if (typeof w.callback === "function") {
        try {
          w.callback(w.value, app.canvas, node, [0, 0], undefined);
        } catch {
          // Ignore callback errors if widget isn't mounted yet
        }
      }
    }
  }
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "comfy_tatami_controls.ui",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    const defaults = CONTROL_DEFAULTS[nodeData.name];
    if (!defaults) return;

    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const res = origCreated?.apply(this, arguments);

      // Add a single clean Reset button widget (non-serialized so workflow JSON stays untouched)
      const hasReset = this.widgets?.some((w) => w.name === "↺ Reset Defaults");
      if (!hasReset) {
        const btn = this.addWidget("button", "↺ Reset Defaults", null, () => {
          resetNodeWidgets(this, defaults);
        });
        if (btn) {
          btn.serialize = false;
        }
      }

      // Hide custom-node pack source badge on this node
      stripPackBadge(this);
      setTimeout(() => stripPackBadge(this), 0);

      // Ensure node height fits the added button cleanly
      const sz = this.computeSize?.();
      if (sz && this.size) {
        this.setSize?.([Math.max(this.size[0], sz[0]), Math.max(this.size[1], sz[1])]);
      }
      return res;
    };

    const origConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const res = origConfigure?.apply(this, arguments);
      stripPackBadge(this);
      setTimeout(() => stripPackBadge(this), 0);
      return res;
    };

    const origDrawBg = nodeType.prototype.onDrawBackground;
    nodeType.prototype.onDrawBackground = function () {
      stripPackBadge(this);
      return origDrawBg?.apply(this, arguments);
    };
  },
});
