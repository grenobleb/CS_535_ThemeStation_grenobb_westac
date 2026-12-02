# move data_rgb (concept image + 6 views of the concept image)
#
# --obj_name is a SOURCE match: it is tested with f.startswith() against the concept
# image filenames, and it also names the per-scene subdirectory under --views_root.
# --dest_name is the DESTINATION directory under data/data_rgb. They are separate
# because the destination used to be derived from the source filename, so it was always
# the plain obj_name; milestone 6 needs InstantMesh-derived views written beside, not
# over, the Wonder3D baseline's priors. Passing the new key as --obj_name instead would
# match no concept image at all, produce an empty destination, and not error.
import shutil
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--obj_name", type=str, default=None, help="if None run all images under test_img_dir"
)
parser.add_argument(
    "--dest_name",
    type=str,
    default=None,
    help="destination directory under data/data_rgb; default None keeps the previous "
         "behaviour of naming it after the source concept image",
)
parser.add_argument(
    "--views_root",
    type=str,
    default="../Wonder3D/outputs/cropsize-192-cfg3.0",
    help="root holding one subdirectory of six rgb_*.png views per scene; the default is "
         "Wonder3D's diffusion output, and the instantmesh backend passes its ortho "
         "renders instead. These become DreamBooth's training images.",
)
parser.add_argument(
    "--test_img_dir",
    type=str,
    required=True,
    default='"data/concept_images/elevation_0',
    help="",
)
args = parser.parse_args()

obj_name_list = []

if args.obj_name is not None:
    obj_name_list.append(args.obj_name)

include_normal = False
variation_image_root = (
    f"../{args.test_img_dir}"
)
views_6_root = args.views_root
data_rgb_dir = (
    "data/data_rgb"
)
if include_normal:
    data_rgb_dir += "_normal"

for f in os.listdir(variation_image_root):
    scene = None
    scene_name = None
    for obj_name in obj_name_list:
        if f.startswith(obj_name):
            # `scene` names the source view subdirectory under views_6_root and must stay
            # derived from the concept image's own filename.
            scene = f.split(".png")[0]
            if args.dest_name is not None:
                scene_name = args.dest_name
            elif "_clipdrop-background-removal.png" in f:
                scene_name = f.split("_clipdrop-background-removal.png")[0]
            else:
                scene_name = scene
            os.makedirs(os.path.join(data_rgb_dir, scene_name), exist_ok=True)
            shutil.copy(
                os.path.join(variation_image_root, f),
                os.path.join(data_rgb_dir, scene_name, f),
            )
            break
    if scene is not None and scene_name is not None:
        for view_f in os.listdir(os.path.join(views_6_root, scene)):
            if view_f.startswith("rgb"):
                shutil.copy(
                    os.path.join(views_6_root, scene, view_f),
                    os.path.join(data_rgb_dir, scene_name, view_f),
                )
        if include_normal:
            for view_f in os.listdir(os.path.join(views_6_root, scene, "normals")):
                if view_f.startswith("normals"):
                    shutil.copy(
                        os.path.join(views_6_root, scene, "normals", view_f),
                        os.path.join(data_rgb_dir, scene_name, view_f),
                    )
