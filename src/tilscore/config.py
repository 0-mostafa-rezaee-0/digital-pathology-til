"""Shared constants. Every length is in micrometers unless the name says pixels."""

MPP = 0.5  # working resolution, micrometers per pixel
STRIDE = 2  # network output is one value per STRIDE x STRIDE input pixels
OUT_MPP = MPP * STRIDE  # 1 um per output pixel

# Tissue classes predicted by the network
EPITHELIUM, STROMA, OTHER, IGNORE = 0, 1, 2, 255
TISSUE_NAMES = ("epithelium", "stroma", "other")

# The published TIGER baseline gives each detected TIL an 8 x 8 um square.
# We use a disc with the same area, so that overlapping cells are not counted twice.
TIL_AREA_UM2 = 64.0
TIL_RADIUS_UM = (TIL_AREA_UM2 / 3.141592653589793) ** 0.5  # 4.51 um

# Two centers closer than this are taken to be the same nucleus when matching or de-duplicating.
MATCH_UM = 4.0
NMS_UM = 3.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# PanopTILs "refined" files say 0.25 um per pixel. Registration against NuCLS fields (scripts/02) gives 0.300.
PANOPTILS_TRUE_MPP = 0.300
