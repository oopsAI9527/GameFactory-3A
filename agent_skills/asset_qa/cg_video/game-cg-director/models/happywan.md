# HappyWan and HappyWan Prime model profile

```json machine-checks
{
  "model": "happywan",
  "min_duration_sec": 2,
  "max_duration_sec": 45,
  "max_reference_images": 50,
  "max_reference_videos": 0,
  "max_reference_audio": 0
}
```

## Limits

- Output: 2–45 whole seconds. Use 21:9, 16:9, 4:3, 1:1, 3:4, or 9:16 for
  `aspect_ratio`. For I2VA and FL2VA, frame the supplied images for the intended
  aspect ratio because the API uses an adaptive ratio.
- Prompt length: at most 25,000 characters.
- Ref2VA: 1–50 images. Video and audio references are not supported.
- Each image must be 240–8000 pixels per side, with an aspect ratio no wider
  than 8:1 or taller than 1:8 and a PNG representation no larger than 30 MB.

## Prompt composition

Describe the subject, observable action, setting, camera, and desired sound.
Write shots in playback order. Keep output controls out of the prompt.

- T2VA: begin with the subject and opening composition.
- I2VA: describe what starts moving from the supplied `first_frame_path`.
- FL2VA: describe the transition from `first_frame_path` to `last_frame_path`.
- Ref2VA: bind each image to a subject, prop, or visual attribute. `Image 1`
  is the first item in `reference_image_paths`, `Image 2` the second, and so on.
