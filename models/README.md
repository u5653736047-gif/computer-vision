# Deep keypoint model weights

`xfeat.onnx` — XFeat keypoint detector + 64-d descriptor (CVPR 2024,
"XFeat: Accelerated Features for Lightweight Image Matching"), the ONNX export
used by OpenCV's test suite.

- Source: `opencv/opencv_extra` @ branch `5.x`,
  `testdata/dnn/onnx/models/xfeat.onnx`
  (<https://github.com/opencv/opencv_extra/blob/5.x/testdata/dnn/onnx/models/xfeat.onnx>)
- Size: 2,794,711 bytes
- SHA-256: `be217628f409ddf3d10148276f99b96eebd5b8a07a40f7b285652e18de0e7ec4`
- Runtime: OpenCV >= 5.1 (`cv2.XFeat_createFromMemory`), no PyTorch needed.
- Input: `[1, 1, 640, 640]` grayscale, ImageNet-style scaling done inside the
  OpenCV wrapper; outputs `output_feats` (descriptor grid), `output_keypoints`
  (65-channel cell logits = 64-d descriptor + 1-d score), `output_heatmap`.
- Licence: XFeat code/weights are released for research use (see the
  official repository <https://github.com/verlab/accelerated_features>).

The model path contains non-ASCII characters in this workspace, so
`fundus_auth/features_deep.py` reads the file with `np.fromfile` and passes
the byte buffer to `cv2.XFeat_createFromMemory`.
