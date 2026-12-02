import nodes
import node_helpers
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import comfy.model_management
import comfy.utils
from nodes import ConditioningCombine
from comfy_api.latest import io


class DyPE_Encode:
    """
    A combined text encoding node for FLUX models that supports dual text encoders
    (CLIP L and T5-XXL tokens) and resolution conditioning.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip": ("CLIP",),
                "clip_l": ("STRING", {"multiline": True, "default": "A beautiful landscape", "dynamic_prompts": True}),
                "t5xxl": ("STRING", {"multiline": True, "default": "detailed background with stunning atmosphere",
                                     "dynamic_prompts": True}),
                "guidance": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 100.0, "step": 0.1, "display": "number"}),
                "width": ("INT", {"default": 2048, "min": 256, "max": 4096, "step": 8, "display": "number"}),
                "height": ("INT", {"default": 2048, "min": 256, "max": 4096, "step": 8, "display": "number"}),
            },
        }

    # We will return the conditioned prompt and the guidance value
    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("positive_conditioning", "guidance_out")
    FUNCTION = "encode"
    CATEGORY = "DyPE/Encoding"

    def encode(self, clip, clip_l, t5xxl, guidance, width, height, **kwargs):
        # 1. Tokenize base prompts
        tokens = {}
        if clip_l:
            tokens = clip.tokenize(clip_l)
        if t5xxl:
            tokens["t5xxl"] = clip.tokenize(t5xxl).get("t5xxl")

        # 2. Build the add_dict using the flat keys expected by Flux & DyPE patchers
        add_dict = {
            "width": width,
            "height": height,
            "target_width": width,
            "target_height": height,
            "crop_w": 0,
            "crop_h": 0,
            "guidance": guidance
        }

        # 3. Pass add_dict directly into the encoding function
        positive_cond = clip.encode_from_tokens_scheduled(tokens, add_dict=add_dict)

        return (positive_cond, guidance)


class MultiAttentionConditioning:
    """
    A combined text encoding and regional masking node for FLUX models
    supporting dual text encoders (CLIP L and T5-XXL), resolution conditioning,
    reference latents, and advanced mask manipulation. Automatically adapts
    canvas dimensions from reference images or masks, scaling with inputs_count.
    """

    @classmethod
    def INPUT_TYPES(s):
        inputs = {
            "required": {
                "clip": ("CLIP", {"tooltip": "Clip_l and t5xxl Dual clip for conditioning workflow using Flux model."}),
                "vae": ("VAE", {"tooltip": "VAE from Flux workflow."}),
                "empty_latent_width": ("INT", {"default": 2048, "min": 256, "max": 4096, "step": 8,
                                               "tooltip": "Set the width to be used by the DyPE conditioning method and Latent resolution when no images or masks are used."}),
                "empty_latent_height": ("INT", {"default": 2048, "min": 256, "max": 4096, "step": 8,
                                                "tooltip": "Set the height to be used by the DyPE conditioning method and Latent resolution when no images or masks are used."}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 100, "tooltip": "The number of latent images in the batch."}),
                "reference_latents_method": (["offset", "index", "uxo/uno"],
                                             {"default": "index",
                                              "tooltip": "Select how connected Reference images will be translated into conditioning."}),
                "use_combined_conditioning_masks": ("BOOLEAN", {"default": False, "tooltip": "Use conditioning masks combined result instead of inpainting mask."}),
                f"negative_guidance": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "precision": 1,
                                                 "tooltip": "Sets the classifier-free guidance scale for the negative conditioning."}),
                "encode_for_chroma_model": ("BOOLEAN", {"default": False, "tooltip": "encode based on Chroma model"}),
                "inputs_count": ("INT", {"default": 1, "min": 1, "max": 20, "step": 1,
                                         "tooltip": "Number of active regional conditioning branches."}),
            },
            "optional": {
                "image_to_latent": ("IMAGE", {
                    "tooltip": "Optional Image for inpaint workflow."}),
                "inpainting_mask": ("MASK", {
                    "tooltip": "Optional Mask for inpaint workflow."}),
                "negative_clip_l": ("STRING",
                                     {"multiline": False, "default": "", "dynamic_prompts": True, "forceInput": True,
                                      "tooltip": "Negative Clip_l prompt for Dual clip conditioning workflow using Flux model."}),
                "negative_t5xxl": ("STRING",
                                    {"multiline": False, "default": "", "dynamic_prompts": True, "forceInput": True,
                                     "tooltip": "Negative t5xxl prompt for Dual clip conditioning workflow using Flux model."}),
            }
        }
        # Dynamically populate optional inputs up to the maximum inputs_count (20)
        for i in range(1, 21):
            inputs["optional"].update({
                f"positive_clip_l_{i}": ("STRING",
                                {"multiline": False, "default": "", "dynamic_prompts": True, "forceInput": True,
                                 "tooltip": "Positive Clip_l prompt for Dual clip conditioning workflow using Flux model."}),
                f"positive_t5xxl_{i}": ("STRING",
                               {"multiline": False, "default": "", "dynamic_prompts": True, "forceInput": True,
                                "tooltip": "Positive t5xxl prompt for Dual clip conditioning workflow using Flux model."}),
                f"positive_guidance_{i}": ("FLOAT",
                                           {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "precision": 1,
                                            "tooltip": "Sets the classifier-free guidance scale for this positive conditioning."}),
                f"reference_to_conditioning_{i}": ("IMAGE", {
                    "tooltip": "Optional Reference Image used for structural conditioning latents."}),
                f"conditioning_mask_{i}": ("MASK", {
                    "tooltip": "Optional Mask to set where in the canvas the conditioning will be applied."}),
                f"conditioning_mask_{i}_blur": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1,
                                           "tooltip": "Gaussian blur applied to the mask image."}),
                f"conditioning_mask_{i}_resize": ("INT", {"default": 0, "min": -256, "max": 256, "step": 1,
                                             "tooltip": "Expand or Shrink the mask size."}),
                f"conditioning_mask_{i}_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "precision": 2,
                                                 "tooltip": "How much this mask blends with the others."}),
            })
        return inputs

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "IMAGE", "LATENT", "MASK", "BOOLEAN")
    RETURN_NAMES = ("positive_conditioning_combined", "negative_conditioning", "references_combined", "out_latent",
                    "masks_combined", "use_masks")
    FUNCTION = "combine"
    CATEGORY = "DyPE/Encoding/masking/conditioning"
    DESCRIPTION = "Create a new batch of empty latent images to be denoised via sampling."
    SEARCH_ALIASES = ["combine", "empty latent", "inpainting", "masking", "conditioning", "encoding", "cross-attention", "DyPE"]

    def combine(self, clip, vae, reference_latents_method, empty_latent_width, empty_latent_height, batch_size,
                inputs_count, use_combined_conditioning_masks, encode_for_chroma_model, **kwargs):
        use_masks = False
        clip = clip.clone()

        positive_conditioning_combined = None
        negative_conditioning = None

        image_to_latent = kwargs.get("image_to_latent", None)
        inpainting_mask = kwargs.get("inpainting_mask", None)
        canvas_h, canvas_w = empty_latent_height, empty_latent_width

        # 1. Determine canvas resolution from inpaint image, reference images, or conditioning masks
        if image_to_latent is not None:
            canvas_h, canvas_w = image_to_latent.shape[1], image_to_latent.shape[2]
        else:
            for i in range(1, inputs_count + 1):
                ref_img = kwargs.get(f"reference_to_conditioning_{i}", None)
                mask_tensor = kwargs.get(f"conditioning_mask_{i}", None)
                if ref_img is not None:
                    canvas_h, canvas_w = ref_img.shape[1], ref_img.shape[2]
                    break
                if mask_tensor is not None:
                    canvas_h, canvas_w = mask_tensor.shape[-2], mask_tensor.shape[-1]
                    break

        negative_clip_l = kwargs.get("negative_clip_l", "") or ""
        negative_t5xxl = kwargs.get("negative_t5xxl", "") or ""
        negative_guidance = kwargs.get("negative_guidance", 1.0)

        # Tokenize and encode base prompts clip.tokenize(t5xxl).get("t5xxl")
        tokens = clip.tokenize(negative_clip_l)
        t5_tokens = clip.tokenize(negative_t5xxl)
        if "t5xxl" in t5_tokens:
            tokens["t5xxl"] = t5_tokens["t5xxl"]

        # Inject add_dict (Resolution & Guidance) using resolved canvas dimensions
        add_dict = {
            "width": canvas_w,
            "height": canvas_h,
            "target_width": canvas_w,
            "target_height": canvas_h,
            "crop_w": 0,
            "crop_h": 0,
            "guidance": negative_guidance,
        }
        negative_cond = clip.encode_from_tokens_scheduled(tokens, add_dict=add_dict)
        if encode_for_chroma_model:
            negative_cond = clip.encode_from_tokens_scheduled(tokens)

        # automatically zero out negative if left empty
        if not negative_clip_l and not negative_t5xxl:
            negative_conditioning = []
            for t in negative_cond:
                d = t[1].copy()
                for key in ("pooled_output", "conditioning_lyrics", "conditioning_scale", "direct_context"):
                    if d.get(key, None) is not None:
                        d[key] = torch.zeros_like(d[key])
                negative_conditioning.append([torch.zeros_like(t[0]), d])
        else:
            negative_conditioning = negative_cond

        device = comfy.model_management.intermediate_device()
        positive_cond_combine_node = ConditioningCombine()

        # Initialize canvas tensors
        masks_combined = torch.zeros((1, canvas_h, canvas_w), dtype=torch.float32, device=device)
        references_combined = torch.zeros((1, canvas_h, canvas_w, 3), dtype=torch.float32, device=device)

        # Helper function mirroring ConditioningSetMask behavior
        def append_helper(cond_list, mask_tensor, strength_val, set_area_to_bounds):
            new_cond = []
            for t in cond_list:
                n = [t[0], t[1].copy()]
                n[1]["mask"] = mask_tensor
                n[1]["set_area_to_bounds"] = set_area_to_bounds
                n[1]["mask_strength"] = strength_val
                new_cond.append(n)
            return new_cond

        has_any_ref_latent = False

        # 2. Loop through active branches
        for i in range(1, inputs_count + 1):
            clip_l = kwargs.get(f"positive_clip_l_{i}", "") or ""
            t5xxl = kwargs.get(f"positive_t5xxl_{i}", "") or ""
            guidance = kwargs.get(f"positive_guidance_{i}", 1.0)
            ref_image_cond = kwargs.get(f"reference_to_conditioning_{i}", None)
            mask = kwargs.get(f"conditioning_mask_{i}", None)
            blur_amount = kwargs.get(f"conditioning_mask_{i}_blur", 0)
            resize_amount = kwargs.get(f"conditioning_mask_{i}_resize", 0)
            strength = kwargs.get(f"conditioning_mask_{i}_strength", 1.0)

            # Tokenize and encode base prompts clip.tokenize(t5xxl).get("t5xxl")
            tokens = clip.tokenize(clip_l)
            t5_tokens = clip.tokenize(t5xxl)
            if "t5xxl" in t5_tokens:
                tokens["t5xxl"] = t5_tokens["t5xxl"]

            # Build flat add_dict with resolution and guidance for this branch
            add_dict = {
                "width": canvas_w,
                "height": canvas_h,
                "target_width": canvas_w,
                "target_height": canvas_h,
                "crop_w": 0,
                "crop_h": 0,
                "guidance": guidance,
            }
            current_cond = clip.encode_from_tokens_scheduled(tokens, add_dict=add_dict)
            if encode_for_chroma_model:
                current_cond = clip.encode_from_tokens_scheduled(tokens)

            # Reset processed_mask each iteration to prevent scope leakage between branches
            processed_mask = None

            # Process Mask (Resize, Blur, and Region Application via Helper)
            if mask is not None:
                mask = mask.to(device)
                if mask.dim() == 2:
                    mask = mask.unsqueeze(0)

                if mask.shape[1] != canvas_h or mask.shape[2] != canvas_w:
                    mask = comfy.utils.common_upscale(
                        mask.unsqueeze(1), canvas_w, canvas_h, "nearest-exact", "disabled"
                    ).squeeze(1)

                if resize_amount != 0:
                    kernel_size = abs(resize_amount) * 2 + 1
                    pad = abs(resize_amount)
                    if resize_amount > 0:
                        mask = F.max_pool2d(mask.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=pad).squeeze(1)
                    else:
                        mask = -F.max_pool2d(-mask.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=pad).squeeze(1)

                if blur_amount > 0:
                    k_blur = blur_amount + 1 if blur_amount % 2 == 0 else blur_amount
                    mask = TF.gaussian_blur(mask.unsqueeze(1), kernel_size=[k_blur, k_blur]).squeeze(1)

                processed_mask = torch.clamp(mask, 0.0, 1.0)
                masks_combined = torch.maximum(masks_combined, processed_mask)
                current_cond = append_helper(current_cond, processed_mask, strength, set_area_to_bounds=True)
                use_masks = True

            # Handle Reference Image to Latent Conditioning & Compositing
            if ref_image_cond is not None:
                has_any_ref_latent = True
                ref_image_cond = ref_image_cond.to(device)
                if ref_image_cond.shape[1] != canvas_h or ref_image_cond.shape[2] != canvas_w:
                    ref_image_perm = ref_image_cond.movedim(-1, 1)
                    ref_image_perm = comfy.utils.common_upscale(
                        ref_image_perm, canvas_w, canvas_h, "nearest-exact", "disabled"
                    )
                    ref_image_cond = ref_image_perm.movedim(1, -1)

                # Encode and inject reference latents into current branch condition with append=True
                latents = vae.encode(ref_image_cond[:, :, :, :3])
                current_cond = node_helpers.conditioning_set_values(
                    current_cond,
                    {"reference_latents": [latents]},
                    append=True,
                )

                # Apply mask to reference image channels if a mask exists for this branch
                if processed_mask is not None:
                    masked_ref = ref_image_cond[:, :, :, :3] * processed_mask.unsqueeze(-1)
                else:
                    masked_ref = ref_image_cond[:, :, :, :3]

                references_combined = torch.maximum(references_combined, masked_ref)

            # Merge conditionings
            if positive_conditioning_combined is None:
                positive_conditioning_combined = current_cond
            else:
                positive_conditioning_combined = positive_cond_combine_node.combine(
                    positive_conditioning_combined, current_cond
                )[0]

        if positive_conditioning_combined is None:
            raise ValueError("MultiAttentionConditioning: At least one valid prompt branch must be provided.")

        if has_any_ref_latent:
            method = "uxo" if ("uxo" in reference_latents_method or "uso" in reference_latents_method) else reference_latents_method
            positive_conditioning_combined = node_helpers.conditioning_set_values(
                positive_conditioning_combined,
                {"reference_latents_method": method},
            )

        latent_samples = torch.zeros((batch_size, 4, canvas_h // 8, canvas_w // 8), dtype=torch.float32, device=device)
        out_latent = {"samples": latent_samples}

        # Inpainting Override Latent
        if image_to_latent is not None:
            noise_mask = True
            x = (image_to_latent.shape[1] // 8) * 8
            y = (image_to_latent.shape[2] // 8) * 8
            active_mask = None
            if use_combined_conditioning_masks:
                use_masks = True
                active_mask = masks_combined
            elif inpainting_mask is not None:
                use_masks = True
                active_mask = inpainting_mask.to(device)

            if active_mask is None:
                active_mask = torch.ones((1, image_to_latent.shape[1], image_to_latent.shape[2]), dtype=torch.float32, device=device)

            mask = torch.nn.functional.interpolate(
                active_mask.reshape((-1, 1, active_mask.shape[-2], active_mask.shape[-1])),
                size=(image_to_latent.shape[1], image_to_latent.shape[2]),
                mode="nearest-exact",
            )

            orig_image_to_latent = image_to_latent.to(device)
            image_to_latent = orig_image_to_latent.clone()
            if image_to_latent.shape[1] != x or image_to_latent.shape[2] != y:
                x_offset = (image_to_latent.shape[1] % 8) // 2
                y_offset = (image_to_latent.shape[2] % 8) // 2
                image_to_latent = image_to_latent[:, x_offset : x + x_offset, y_offset : y + y_offset, :]
                mask = mask[:, :, x_offset : x + x_offset, y_offset : y + y_offset]

            m = (1.0 - mask.round()).squeeze(1)
            for c_idx in range(3):
                image_to_latent[:, :, :, c_idx] -= 0.5
                image_to_latent[:, :, :, c_idx] *= m
                image_to_latent[:, :, :, c_idx] += 0.5
            concat_latent = vae.encode(image_to_latent)
            orig_latent = vae.encode(orig_image_to_latent)

            out_latent = {"samples": orig_latent}
            if noise_mask:
                out_latent["noise_mask"] = mask

            positive_conditioning_combined = node_helpers.conditioning_set_values(
                positive_conditioning_combined,
                {"concat_latent_image": concat_latent, "concat_mask": mask},
            )
            negative_conditioning = node_helpers.conditioning_set_values(
                negative_conditioning,
                {"concat_latent_image": concat_latent, "concat_mask": mask},
            )

        return (
            positive_conditioning_combined,
            negative_conditioning,
            references_combined,
            out_latent,
            masks_combined,
            use_masks,
        )


class MultiAttentionConditioningFlux2:
    """
    A combined text encoding and regional masking node for FLUX.2 models
    using the mistral_3_small CLIP encoder, resolution/guidance conditioning,
    reference latents, and regional mask manipulation.
    """

    @classmethod
    def INPUT_TYPES(s):
        inputs = {
            "required": {
                "clip": ("CLIP", {
                    "tooltip": "FLUX.2 mistral_3_small CLIP text encoder."
                }),
                "vae": ("VAE", {
                    "tooltip": "VAE from the FLUX.2 workflow (16x downscale, 32 latent channels)."
                }),
                "empty_latent_width": ("INT", {
                    "default": 2048, "min": 256, "max": 4096, "step": 16,
                    "tooltip": "Canvas width (multiple of 16) used when no reference image or mask sets resolution."
                }),
                "empty_latent_height": ("INT", {
                    "default": 2048, "min": 256, "max": 4096, "step": 16,
                    "tooltip": "Canvas height (multiple of 16) used when no reference image or mask sets resolution."
                }),
                "batch_size": ("INT", {
                    "default": 1, "min": 1, "max": 100,
                    "tooltip": "Number of latent images in the batch."
                }),
            },
            "optional": {
                "image_to_latent": ("IMAGE", {
                    "tooltip": "Optional base image for inpainting workflows."
                }),
                "inpainting_mask": ("MASK", {
                    "tooltip": "Optional mask for inpainting workflows."
                }),
                "negative_prompt": ("STRING", {
                    "multiline": False, "default": "", "dynamic_prompts": True, "forceInput": True,
                    "tooltip": "Negative prompt encoded via mistral_3_small for FLUX.2."
                }),
                "negative_guidance": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "precision": 1,
                    "tooltip": "Guidance value injected into negative conditioning metadata."
                }),
                "reference_latents_method": (["offset", "index", "uxo/uno"], {
                    "default": "index",
                    "tooltip": "How connected reference images are mapped into conditioning."
                }),
                "use_combined_conditioning_masks": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Use combined conditioning masks instead of inpainting_mask for inpainting."
                }),
                "inputs_count": ("INT", {
                    "default": 1, "min": 1, "max": 20, "step": 1,
                    "tooltip": "Number of active regional conditioning branches."
                }),
            }
        }

        for i in range(1, 21):
            inputs["optional"].update({
                f"positive_prompt_{i}": ("STRING", {
                    "multiline": False, "default": "", "dynamic_prompts": True, "forceInput": True,
                    "tooltip": f"Positive prompt {i} encoded via mistral_3_small for FLUX.2."
                }),
                f"positive_guidance_{i}": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "precision": 1,
                    "tooltip": f"Guidance value injected into positive branch {i} conditioning metadata."
                }),
                f"reference_to_conditioning_{i}": ("IMAGE", {
                    "tooltip": f"Optional reference image {i} encoded into reference_latents."
                }),
                f"conditioning_mask_{i}": ("MASK", {
                    "tooltip": f"Optional spatial mask {i} for regional conditioning."
                }),
                f"conditioning_mask_{i}_blur": ("INT", {
                    "default": 0, "min": 0, "max": 256, "step": 1,
                    "tooltip": "Gaussian blur radius applied to conditioning mask."
                }),
                f"conditioning_mask_{i}_resize": ("INT", {
                    "default": 0, "min": -256, "max": 256, "step": 1,
                    "tooltip": "Dilate (positive) or erode (negative) mask in pixels."
                }),
                f"conditioning_mask_{i}_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "precision": 2,
                    "tooltip": "Mask blend strength for this conditioning branch."
                }),
            })

        return inputs

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "IMAGE", "LATENT", "MASK", "BOOLEAN")
    RETURN_NAMES = (
        "positive_conditioning_combined",
        "negative_conditioning",
        "references_combined",
        "out_latent",
        "masks_combined",
        "use_masks",
    )
    FUNCTION = "combine"
    CATEGORY = "DyPE/Encoding/masking/conditioning/Flux2"
    DESCRIPTION = "Encode mistral_3_small prompts with regional masks, reference latents, and FLUX.2 latent sizing."
    SEARCH_ALIASES = ["combine", "flux2", "mistral", "empty latent", "inpainting", "masking", "conditioning", "DyPE"]

    @staticmethod
    def _encode_mistral_prompt(clip_obj, text: str, width: int, height: int, guidance: float):
        tokens = clip_obj.tokenize(text or "")
        add_dict = {
            "width": width,
            "height": height,
            "target_width": width,
            "target_height": height,
            "crop_w": 0,
            "crop_h": 0,
            "guidance": guidance,
        }
        return clip_obj.encode_from_tokens_scheduled(tokens, add_dict=add_dict)

    @staticmethod
    def _get_branch_prompt(kwargs: dict, idx: int) -> str:
        direct = kwargs.get(f"positive_prompt_{idx}", "") or ""
        if direct:
            return direct

    def combine(
        self,
        clip,
        vae,
        reference_latents_method,
        empty_latent_width,
        empty_latent_height,
        batch_size,
        inputs_count,
        use_combined_conditioning_masks,
        negative_guidance=1.0,
        **kwargs,
    ):
        use_masks = False
        clip = clip.clone()
        device = comfy.model_management.intermediate_device()

        positive_conditioning_combined = None
        negative_conditioning = None

        image_to_latent = kwargs.get("image_to_latent", None)
        inpainting_mask = kwargs.get("inpainting_mask", None)
        canvas_h = (empty_latent_height // 16) * 16
        canvas_w = (empty_latent_width // 16) * 16

        # 1. Resolve canvas dimensions from inpaint image, reference images, or masks
        if image_to_latent is not None:
            canvas_h = (image_to_latent.shape[1] // 16) * 16
            canvas_w = (image_to_latent.shape[2] // 16) * 16
        else:
            for i in range(1, inputs_count + 1):
                ref_img = kwargs.get(f"reference_to_conditioning_{i}", None)
                mask_tensor = kwargs.get(f"conditioning_mask_{i}", None)
                if ref_img is not None:
                    canvas_h = (ref_img.shape[1] // 16) * 16
                    canvas_w = (ref_img.shape[2] // 16) * 16
                    break
                if mask_tensor is not None:
                    canvas_h = (mask_tensor.shape[-2] // 16) * 16
                    canvas_w = (mask_tensor.shape[-1] // 16) * 16
                    break

        canvas_h = max(16, canvas_h)
        canvas_w = max(16, canvas_w)

        # 2. Encode negative prompt via mistral_3_small
        neg_text = (kwargs.get("negative_prompt", "") or "").strip()

        negative_cond = self._encode_mistral_prompt(clip, neg_text, canvas_w, canvas_h, negative_guidance)
        if not neg_text:
            negative_conditioning = []
            for t in negative_cond:
                d = t[1].copy()
                for key in ("pooled_output", "conditioning_lyrics", "conditioning_scale", "direct_context"):
                    if d.get(key, None) is not None:
                        d[key] = torch.zeros_like(d[key])
                negative_conditioning.append([torch.zeros_like(t[0]), d])
        else:
            negative_conditioning = negative_cond

        positive_cond_combine_node = ConditioningCombine()
        masks_combined = torch.zeros((1, canvas_h, canvas_w), dtype=torch.float32, device=device)
        references_combined = torch.zeros((1, canvas_h, canvas_w, 3), dtype=torch.float32, device=device)

        def append_helper(cond_list, mask_tensor, strength_val, set_area_to_bounds):
            new_cond = []
            for t in cond_list:
                n = [t[0], t[1].copy()]
                n[1]["mask"] = mask_tensor
                n[1]["set_area_to_bounds"] = set_area_to_bounds
                n[1]["mask_strength"] = strength_val
                new_cond.append(n)
            return new_cond

        has_any_ref_latent = False

        # 3. Encode active regional branches
        for i in range(1, inputs_count + 1):
            prompt_text = self._get_branch_prompt(kwargs, i)
            guidance = kwargs.get(f"positive_guidance_{i}", 1.0)
            ref_image_cond = kwargs.get(f"reference_to_conditioning_{i}", None)
            mask = kwargs.get(f"conditioning_mask_{i}", None)
            blur_amount = kwargs.get(f"conditioning_mask_{i}_blur", 0)
            resize_amount = kwargs.get(f"conditioning_mask_{i}_resize", 0)
            strength = kwargs.get(f"conditioning_mask_{i}_strength", 1.0)

            current_cond = self._encode_mistral_prompt(clip, prompt_text, canvas_w, canvas_h, guidance)
            processed_mask = None

            if mask is not None:
                mask = mask.to(device)
                if mask.dim() == 2:
                    mask = mask.unsqueeze(0)

                if mask.shape[1] != canvas_h or mask.shape[2] != canvas_w:
                    mask = comfy.utils.common_upscale(
                        mask.unsqueeze(1), canvas_w, canvas_h, "nearest-exact", "disabled"
                    ).squeeze(1)

                if resize_amount != 0:
                    kernel_size = abs(resize_amount) * 2 + 1
                    pad = abs(resize_amount)
                    if resize_amount > 0:
                        mask = F.max_pool2d(mask.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=pad).squeeze(1)
                    else:
                        mask = -F.max_pool2d(-mask.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=pad).squeeze(1)

                if blur_amount > 0:
                    k_blur = blur_amount + 1 if blur_amount % 2 == 0 else blur_amount
                    mask = TF.gaussian_blur(mask.unsqueeze(1), kernel_size=[k_blur, k_blur]).squeeze(1)

                processed_mask = torch.clamp(mask, 0.0, 1.0)
                masks_combined = torch.maximum(masks_combined, processed_mask)
                current_cond = append_helper(current_cond, processed_mask, strength, set_area_to_bounds=True)
                use_masks = True

            if ref_image_cond is not None:
                has_any_ref_latent = True
                ref_image_cond = ref_image_cond.to(device)
                if ref_image_cond.shape[1] != canvas_h or ref_image_cond.shape[2] != canvas_w:
                    ref_image_perm = ref_image_cond.movedim(-1, 1)
                    ref_image_perm = comfy.utils.common_upscale(
                        ref_image_perm, canvas_w, canvas_h, "nearest-exact", "disabled"
                    )
                    ref_image_cond = ref_image_perm.movedim(1, -1)

                ref_rgb = ref_image_cond[:, :, :, :3]
                latents = vae.encode(ref_rgb)
                current_cond = node_helpers.conditioning_set_values(
                    current_cond,
                    {"reference_latents": [latents]},
                    append=True,
                )

                masked_ref = ref_rgb * processed_mask.unsqueeze(-1) if processed_mask is not None else ref_rgb
                references_combined = torch.maximum(references_combined, masked_ref)

            if positive_conditioning_combined is None:
                positive_conditioning_combined = current_cond
            else:
                positive_conditioning_combined = positive_cond_combine_node.combine(
                    positive_conditioning_combined, current_cond
                )[0]

        if positive_conditioning_combined is None:
            raise ValueError("MultiAttentionConditioningFlux2: At least one branch must be evaluated.")

        if has_any_ref_latent:
            method = "uxo" if ("uxo" in reference_latents_method or "uso" in reference_latents_method) else reference_latents_method
            positive_conditioning_combined = node_helpers.conditioning_set_values(
                positive_conditioning_combined,
                {"reference_latents_method": method},
            )

        # 4. FLUX.2 empty latent (16x spatial downscale, 32 channels)
        latent_channels = getattr(vae, "latent_channels", 32)
        latent_samples = torch.zeros(
            (batch_size, latent_channels, canvas_h // 16, canvas_w // 16),
            dtype=torch.float32,
            device=device,
        )
        out_latent = {"samples": latent_samples}

        # 5. Inpainting override latent (aligned to multiples of 16)
        if image_to_latent is not None:
            orig_h, orig_w = image_to_latent.shape[1], image_to_latent.shape[2]
            aligned_h = (orig_h // 16) * 16
            aligned_w = (orig_w // 16) * 16

            active_mask = None
            if use_combined_conditioning_masks:
                use_masks = True
                active_mask = masks_combined
            elif inpainting_mask is not None:
                use_masks = True
                active_mask = inpainting_mask.to(device)

            if active_mask is None:
                active_mask = torch.ones((1, orig_h, orig_w), dtype=torch.float32, device=device)

            mask = torch.nn.functional.interpolate(
                active_mask.reshape((-1, 1, active_mask.shape[-2], active_mask.shape[-1])),
                size=(orig_h, orig_w),
                mode="nearest-exact",
            )

            orig_img_rgb = image_to_latent[:, :, :, :3].to(device)
            inpaint_img = orig_img_rgb.clone()

            if orig_h != aligned_h or orig_w != aligned_w:
                h_offset = (orig_h % 16) // 2
                w_offset = (orig_w % 16) // 2
                orig_img_rgb = orig_img_rgb[:, h_offset : aligned_h + h_offset, w_offset : aligned_w + w_offset, :]
                inpaint_img = inpaint_img[:, h_offset : aligned_h + h_offset, w_offset : aligned_w + w_offset, :]
                mask = mask[:, :, h_offset : aligned_h + h_offset, w_offset : aligned_w + w_offset]

            m = (1.0 - mask.round()).squeeze(1)
            for c_idx in range(3):
                inpaint_img[:, :, :, c_idx] -= 0.5
                inpaint_img[:, :, :, c_idx] *= m
                inpaint_img[:, :, :, c_idx] += 0.5

            concat_latent = vae.encode(inpaint_img)
            orig_latent = vae.encode(orig_img_rgb)

            out_latent = {"samples": orig_latent, "noise_mask": mask}

            positive_conditioning_combined = node_helpers.conditioning_set_values(
                positive_conditioning_combined,
                {"concat_latent_image": concat_latent, "concat_mask": mask},
            )
            negative_conditioning = node_helpers.conditioning_set_values(
                negative_conditioning,
                {"concat_latent_image": concat_latent, "concat_mask": mask},
            )

        return (
            positive_conditioning_combined,
            negative_conditioning,
            references_combined,
            out_latent,
            masks_combined,
            use_masks,
        )


class MultiAttentionConditioningQwen:
    """
    Adapted regional masking and multi-branch conditioning node for Qwen Image
    (Edit / Edit Plus / 2.1 style CLIP + VAE reference latents and masks).
    """

    @classmethod
    def INPUT_TYPES(s):
        inputs = {
            "required": {
                "clip": ("CLIP", {"tooltip": "Qwen / Qwen-VL CLIP encoder."}),
                "vae": ("VAE", {"tooltip": "Qwen Image VAE for reference and inpaint latents."}),
                "empty_latent_width": ("INT", {
                    "default": 1024, "min": 64, "max": 4096, "step": 16,
                    "tooltip": "Fallback width when no image, reference, or mask sets the canvas."
                }),
                "empty_latent_height": ("INT", {
                    "default": 1024, "min": 64, "max": 4096, "step": 16,
                    "tooltip": "Fallback height when no image, reference, or mask sets the canvas."
                }),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 100}),
                "qwen_mode": (["qwen21", "edit_plus", "edit"], {
                    "default": "qwen21",
                    "tooltip": "qwen21: keep_vision/prevent_empty_text + 32-aligned ref; edit_plus: Picture N vision prompt + 384px VL / 1MP VAE; edit: single-image ~1MP."
                }),
            },
            "optional": {
                "image_to_latent": ("IMAGE", {"tooltip": "Optional image for inpaint/edit latent."}),
                "inpainting_mask": ("MASK", {"tooltip": "Optional mask for inpaint workflow."}),
                "negative_prompt": ("STRING", {"multiline": False, "default": "", "dynamic_prompts": True,
                                               "forceInput": True, "tooltip": "Negative prompt for Qwen conditioning."}),
                "inputs_count": ("INT", {"default": 1, "min": 1, "max": 20, "step": 1,
                                         "tooltip": "Number of active regional conditioning branches."
                }),
                "use_combined_conditioning_masks": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Use combined conditioning masks instead of inpainting_mask."
                }),
            },
        }

        for i in range(1, 21):
            inputs["optional"].update({

                f"positive_prompt_{i}": ("STRING", {"multiline": False, "default": "", "dynamic_prompts": True,
                                                    "forceInput": True, "tooltip": f"Positive prompt for branch {i}."}),
                f"reference_to_conditioning_{i}": ("IMAGE", {"tooltip": f"Optional reference image for branch {i}."}),
                f"conditioning_mask_{i}": ("MASK", {"tooltip": f"Optional spatial mask for branch {i}."}),
                f"conditioning_mask_{i}_blur": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1}),
                f"conditioning_mask_{i}_resize": ("INT", {"default": 0, "min": -256, "max": 256, "step": 1}),
                f"conditioning_mask_{i}_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "precision": 2}),
            })
        return inputs

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "IMAGE", "LATENT", "MASK", "BOOLEAN")
    RETURN_NAMES = (
        "positive_conditioning_combined",
        "negative_conditioning",
        "references_combined",
        "out_latent",
        "masks_combined",
        "use_masks",
    )
    FUNCTION = "combine"
    CATEGORY = "QwenImage/Encoding/masking/conditioning"

    _EDIT_PLUS_TEMPLATE = (
        "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, "
        "objects, background), then explain how the user's text instruction should alter or modify the image. "
        "Generate a new image that meets the user's requirements while maintaining consistency with the original "
        "input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    )

    @staticmethod
    def _resize_to_area(img_bhwc: torch.Tensor, target_area: int, align: int = 8, mode: str = "area") -> torch.Tensor:
        h, w = img_bhwc.shape[1], img_bhwc.shape[2]
        scale = math.sqrt(target_area / max(1, h * w))
        new_w = max(align, round((w * scale) / align) * align)
        new_h = max(align, round((h * scale) / align) * align)
        if (new_h, new_w) == (h, w):
            return img_bhwc
        s = comfy.utils.common_upscale(img_bhwc.movedim(-1, 1), new_w, new_h, mode, "disabled")
        return s.movedim(1, -1)

    @staticmethod
    def _align_qwen21_native(img_bhwc: torch.Tensor) -> torch.Tensor:
        """Keeps the first image's own size rounded to multiples of 32 (equivalent to resolution=0)."""
        img_1 = img_bhwc[:1]
        h, w = img_1.shape[1], img_1.shape[2]
        new_w = max(32, round(w / 32) * 32)
        new_h = max(32, round(h / 32) * 32)
        if (new_h, new_w) == (h, w):
            return img_1
        s = comfy.utils.common_upscale(img_1.movedim(-1, 1), new_w, new_h, "lanczos", "disabled")
        return s.movedim(1, -1)

    @staticmethod
    def _alpha_to_rgb_if_needed(img_bhwc: torch.Tensor) -> torch.Tensor:
        rgb = img_bhwc[:, :, :, :3]
        if img_bhwc.shape[-1] > 3:
            alpha = img_bhwc[:, :, :, 3:4]
            rgb = rgb * alpha + (1.0 - alpha)
        return rgb

    def _encode_qwen_prompt(self, clip, text: str, ref_img_bhwc, vae, qwen_mode: str):
        """Returns (conditioning_list, ref_latent_or_none)."""
        ref_latent = None

        if ref_img_bhwc is None:
            if qwen_mode == "qwen21":
                tokens = clip.tokenize(text, images=[], keep_vision=True, prevent_empty_text=True)
            else:
                tokens = clip.tokenize(text, images=[])
            return clip.encode_from_tokens_scheduled(tokens), None

        if qwen_mode == "edit":
            resized = self._resize_to_area(ref_img_bhwc, 1024 * 1024, align=8, mode="area")
            rgb = resized[:, :, :, :3]
            tokens = clip.tokenize(text, images=[rgb])
            cond = clip.encode_from_tokens_scheduled(tokens)
            if vae is not None:
                ref_latent = vae.encode(rgb)
            return cond, ref_latent

        if qwen_mode == "edit_plus":
            vl_img = self._resize_to_area(ref_img_bhwc, 384 * 384, align=1, mode="area")[:, :, :, :3]
            prefix = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
            tokens = clip.tokenize(
                prefix + text,
                images=[vl_img],
                llama_template=self._EDIT_PLUS_TEMPLATE,
            )
            cond = clip.encode_from_tokens_scheduled(tokens)
            if vae is not None:
                vae_img = self._resize_to_area(ref_img_bhwc, 1024 * 1024, align=8, mode="area")[:, :, :, :3]
                ref_latent = vae.encode(vae_img)
            return cond, ref_latent

        # Default: "qwen21" (keeps reference image at native size rounded to multiples of 32)
        aligned = self._align_qwen21_native(ref_img_bhwc)
        vl_rgb = self._alpha_to_rgb_if_needed(aligned)
        tokens = clip.tokenize(text, images=[vl_rgb], keep_vision=False, prevent_empty_text=True)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if vae is not None:
            ref_latent = vae.encode(aligned)
        return cond, ref_latent

    @staticmethod
    def _zero_conditioning(cond_list):
        zeroed = []
        for t in cond_list:
            d = t[1].copy()
            for key in ("pooled_output", "conditioning_lyrics", "conditioning_scale", "direct_context"):
                if d.get(key, None) is not None:
                    d[key] = torch.zeros_like(d[key])
            zeroed.append([torch.zeros_like(t[0]), d])
        return zeroed

    @staticmethod
    def _apply_mask_to_cond(cond_list, mask_tensor, strength_val: float, set_area_to_bounds: bool = True):
        out = []
        for t in cond_list:
            n = [t[0], t[1].copy()]
            n[1]["mask"] = mask_tensor
            n[1]["set_area_to_bounds"] = set_area_to_bounds
            n[1]["mask_strength"] = strength_val
            out.append(n)
        return out

    def combine(
        self,
        clip,
        vae,
        empty_latent_width,
        empty_latent_height,
        batch_size,
        qwen_mode,
        use_combined_conditioning_masks,
        inputs_count,
        **kwargs,
    ):
        device = comfy.model_management.intermediate_device()
        clip = clip.clone()
        use_masks = False

        image_to_latent = kwargs.get("image_to_latent", None)
        inpainting_mask = kwargs.get("inpainting_mask", None)
        canvas_h, canvas_w = empty_latent_height, empty_latent_width

        # 1. Resolve canvas dimensions
        if image_to_latent is not None:
            canvas_h, canvas_w = image_to_latent.shape[1], image_to_latent.shape[2]
        else:
            for i in range(1, inputs_count + 1):
                ref_img = kwargs.get(f"reference_to_conditioning_{i}", None)
                mask_tensor = kwargs.get(f"conditioning_mask_{i}", None)
                if ref_img is not None:
                    if qwen_mode == "qwen21":
                        aligned_first = self._align_qwen21_native(ref_img.to(device))
                        canvas_h, canvas_w = aligned_first.shape[1], aligned_first.shape[2]
                    else:
                        canvas_h, canvas_w = ref_img.shape[1], ref_img.shape[2]
                    break
                if mask_tensor is not None:
                    canvas_h, canvas_w = mask_tensor.shape[-2], mask_tensor.shape[-1]
                    break

        # Align canvas to 16px for Qwen latent downsampling (H//16, W//16)
        canvas_w = max(16, (canvas_w // 16) * 16)
        canvas_h = max(16, (canvas_h // 16) * 16)

        # 2. Encode negative prompt
        negative_prompt = kwargs.get("negative_prompt", "") or ""
        negative_cond, _ = self._encode_qwen_prompt(
            clip, negative_prompt, None, None, qwen_mode=qwen_mode
        )
        if not negative_prompt.strip():
            negative_conditioning = self._zero_conditioning(negative_cond)
        else:
            negative_conditioning = negative_cond

        # 3. Initialize combined canvases
        masks_combined = torch.zeros((1, canvas_h, canvas_w), dtype=torch.float32, device=device)
        references_combined = torch.zeros((1, canvas_h, canvas_w, 3), dtype=torch.float32, device=device)
        positive_conditioning_combined = None
        cond_combine_node = ConditioningCombine()

        # 4. Process positive branches
        for i in range(1, inputs_count + 1):
            prompt = kwargs.get(f"positive_prompt_{i}", "") or ""
            ref_image_cond = kwargs.get(f"reference_to_conditioning_{i}", None)
            mask = kwargs.get(f"conditioning_mask_{i}", None)
            blur_amount = kwargs.get(f"conditioning_mask_{i}_blur", 0)
            resize_amount = kwargs.get(f"conditioning_mask_{i}_resize", 0)
            strength = kwargs.get(f"conditioning_mask_{i}_strength", 1.0)

            ref_bhwc = ref_image_cond.to(device) if ref_image_cond is not None else None
            current_cond, ref_latent = self._encode_qwen_prompt(
                clip, prompt, ref_bhwc, vae, qwen_mode=qwen_mode
            )

            processed_mask = None
            if mask is not None:
                m_tensor = mask.to(device)
                if m_tensor.dim() == 2:
                    m_tensor = m_tensor.unsqueeze(0)

                if m_tensor.shape[1] != canvas_h or m_tensor.shape[2] != canvas_w:
                    m_tensor = comfy.utils.common_upscale(
                        m_tensor.unsqueeze(1), canvas_w, canvas_h, "nearest-exact", "disabled"
                    ).squeeze(1)

                if resize_amount != 0:
                    kernel_size = abs(resize_amount) * 2 + 1
                    pad = abs(resize_amount)
                    if resize_amount > 0:
                        m_tensor = F.max_pool2d(
                            m_tensor.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=pad
                        ).squeeze(1)
                    else:
                        m_tensor = -F.max_pool2d(
                            -m_tensor.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=pad
                        ).squeeze(1)

                if blur_amount > 0:
                    k_blur = blur_amount + 1 if blur_amount % 2 == 0 else blur_amount
                    m_tensor = TF.gaussian_blur(m_tensor.unsqueeze(1), kernel_size=[k_blur, k_blur]).squeeze(1)

                processed_mask = torch.clamp(m_tensor, 0.0, 1.0)
                masks_combined = torch.maximum(masks_combined, processed_mask)
                current_cond = self._apply_mask_to_cond(current_cond, processed_mask, strength, set_area_to_bounds=True)
                use_masks = True

            if ref_bhwc is not None:
                if ref_latent is not None:
                    current_cond = node_helpers.conditioning_set_values(
                        current_cond,
                        {"reference_latents": [ref_latent]},
                        append=True,
                    )

                ref_resized = ref_bhwc
                if ref_resized.shape[1] != canvas_h or ref_resized.shape[2] != canvas_w:
                    ref_perm = comfy.utils.common_upscale(
                        ref_resized.movedim(-1, 1), canvas_w, canvas_h, "lanczos", "disabled"
                    )
                    ref_resized = ref_perm.movedim(1, -1)

                ref_rgb = ref_resized[:, :, :, :3]
                if processed_mask is not None:
                    ref_rgb = ref_rgb * processed_mask.unsqueeze(-1)
                references_combined = torch.maximum(references_combined, ref_rgb)

            if positive_conditioning_combined is None:
                positive_conditioning_combined = current_cond
            else:
                positive_conditioning_combined = cond_combine_node.combine(
                    positive_conditioning_combined, current_cond
                )[0]

        if positive_conditioning_combined is None:
            raise ValueError("MultiAttentionConditioningQwen: At least one branch must be evaluated.")

        # 5. Build output latent (matches TextEncodeQwenImage21's 64-ch @ H//16, W//16)
        latent_samples = torch.zeros(
            [batch_size, 64, canvas_h // 16, canvas_w // 16],
            dtype=torch.float32,
            device=device,
        )
        out_latent = {"samples": latent_samples}

        # 6. Optional inpaint/edit latent override
        if image_to_latent is not None:
            orig_img = image_to_latent.to(device)
            ih, iw = orig_img.shape[1], orig_img.shape[2]
            aligned_h, aligned_w = (ih // 16) * 16, (iw // 16) * 16

            active_mask = None
            if use_combined_conditioning_masks:
                use_masks = True
                active_mask = masks_combined
            elif inpainting_mask is not None:
                use_masks = True
                active_mask = inpainting_mask.to(device)

            if active_mask is None:
                active_mask = torch.ones((1, ih, iw), dtype=torch.float32, device=device)

            mask_4d = torch.nn.functional.interpolate(
                active_mask.reshape((-1, 1, active_mask.shape[-2], active_mask.shape[-1])),
                size=(ih, iw),
                mode="nearest-exact",
            )

            masked_img = orig_img.clone()
            y_off = (ih % 16) // 2
            x_off = (iw % 16) // 2
            masked_img = masked_img[:, y_off : aligned_h + y_off, x_off : aligned_w + x_off, :]
            mask_crop = mask_4d[:, :, y_off : aligned_h + y_off, x_off : aligned_w + x_off]

            keep_m = (1.0 - mask_crop.round()).squeeze(1)
            for c_idx in range(min(3, masked_img.shape[-1])):
                masked_img[:, :, :, c_idx] = (masked_img[:, :, :, c_idx] - 0.5) * keep_m + 0.5

            if vae is not None:
                concat_latent = vae.encode(masked_img)
                positive_conditioning_combined = node_helpers.conditioning_set_values(
                    positive_conditioning_combined,
                    {"concat_latent_image": concat_latent, "concat_mask": mask_crop},
                )
                negative_conditioning = node_helpers.conditioning_set_values(
                    negative_conditioning,
                    {"concat_latent_image": concat_latent, "concat_mask": mask_crop},
                )

            orig_latent = vae.encode(orig_img)
            out_latent = {"samples": orig_latent}
            out_latent["noise_mask"] = mask_crop

        return (
            positive_conditioning_combined,
            negative_conditioning,
            references_combined,
            out_latent,
            masks_combined,
            use_masks,
        )


class IfConditioningsElseFallback:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "Fallback": ("CONDITIONING",),
                "operation": (["combine", "concat"], {"default": "combine"}),
            },
            "optional": {
                "conditioning_1": ("CONDITIONING",),
                "conditioning_1_switch": ("BOOLEAN", {"default": True, "label_on": "enabled", "label_off": "disabled",
                                               "tooltip": "Use or not conditioning_1"}),

                "conditioning_2": ("CONDITIONING",),
                "conditioning_2_switch": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled",
                                                      "tooltip": "Use or not conditioning_2"}),
                "conditioning_3": ("CONDITIONING",),
                "conditioning_3_switch": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled",
                                                      "tooltip": "Use or not conditioning_3"}),
                "conditioning_4": ("CONDITIONING",),
                "conditioning_4_switch": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled",
                                                      "tooltip": "Use or not conditioning_4"}),
                "conditioning_5": ("CONDITIONING",),
                "conditioning_5_switch": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled",
                                                      "tooltip": "Use or not conditioning_5"}),
                "conditioning_6": ("CONDITIONING",),
                "conditioning_6_switch": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled",
                                                      "tooltip": "Use or not conditioning_6"}),
                "conditioning_7": ("CONDITIONING",),
                "conditioning_7_switch": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled",
                                                      "tooltip": "Use or not conditioning_6"}),
                "conditioning_8": ("CONDITIONING",),
                "conditioning_8_switch": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled",
                                                      "tooltip": "Use or not conditioning_6"}),
            },
        }

    OUTPUT_TOOLTIPS = ("Concatenated or Combined conditionings, otherwise pass the Fallback.",)

    RETURN_TYPES = ("CONDITIONING", )
    RETURN_NAMES = ("combined", )
    FUNCTION = "combine"
    CATEGORY = "logic/conditioning"
    DESCRIPTION = """
    Combines multiple conditioning nodes into one
    """

    @staticmethod
    def combine(operation, **kwargs):
        from nodes import ConditioningCombine
        from nodes import ConditioningConcat
        cond_combine_node = ConditioningCombine()
        cond_concat_node = ConditioningConcat()
        cond = kwargs["Fallback"]
        for c in range(1, 8):
            new_cond = kwargs[f"conditioning_{c}"]
            if kwargs[f"conditioning_{c}_switch"]:
                if operation == "combine":
                    cond = cond_combine_node.combine(cond, new_cond)[0]
                elif operation == "concat":
                    cond = cond_concat_node.concat(cond, new_cond)[0]
        return (cond, )