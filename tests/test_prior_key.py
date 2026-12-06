"""The prior key: a second name, separate from obj_name, for everything the pipeline WRITES.

Milestone 6 regenerates the DreamBooth concept and reference priors from InstantMesh
views so Stage IV has one variable against the Wonder3D baseline. The new priors must
land somewhere that does not collide with the baseline's 13.5 GB of git-ignored,
unrecoverable checkpoints.

Three classes of `obj_name` use, and conflating them is the whole risk:

1. SOURCE lookups stay on the true `obj_name`. `run_move_data_here.py` finds the concept
   image with `f.startswith(obj_name)`; pass the key and it matches nothing, DreamBooth
   trains on an empty directory, and nothing errors.
2. BACKEND-DEPENDENT sources switch with the backend. `views_6_root` is Wonder3D's six
   diffusion views; for the instantmesh backend it must be the InstantMesh ortho renders,
   or the "InstantMesh" prior is trained on Wonder3D images and the milestone proves
   nothing while printing success.
3. DESTINATIONS use the key: data_rgb, both DreamBooth checkpoint trees, img2img_20views,
   rendered_init_images, the log file, and Stage IV's tag.

Prompt derivation must keep coming from the true `obj_name`: run.py builds it as
`" ".join(x for x in obj_name.split("_") if not x.isnumeric())`, so a key used there
would yield "a 3d model of sks instantmesh1024 owl" and poison both priors.

These tests assert on the command STRINGS a single pure builder returns. An earlier
hand-enumeration of call sites already missed `run_train_concept.sh`, whose `$1` sets both
OUTPUT_DIR and --resume_from_checkpoint under `ckpt/base_model/$1_text` -- the 9.0 GB
baseline concept prior. Nothing here runs the pipeline or touches a protected path.
"""
import os
import subprocess
import sys

import pytest

from run import (
    DEFAULT_VIEWS_ROOT,
    build_arg_parser,
    pipeline_commands,
    pipeline_log_path,
    prior_key_for,
    split_image_name,
    stage4_output_dir,
    views_root_for,
    views_root_for_backend,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOVE_DATA_HERE = os.path.join(REPO_ROOT, "dreambooth", "run_move_data_here.py")

OBJ = "owl_1"
IMAGE = "owl_1.png"
KEY = "instantmesh1024_owl_1"

# The nine protected paths from the plan's Global Constraints, minus the coarse-3D fit.
# `exp/mesh-ortho-instantmesh-owl_1` is excluded deliberately: it is a READ-ONLY input
# that both milestone-6 arms train from by design (the plan settles that both arms share
# one coarse checkpoint), so Stage IV's command must name it. Every other protected path
# is a destination this task re-keys, and must not appear in any keyed command.
PROTECTED_DESTINATIONS = [
    "outputs/demo/owl_1",
    "outputs/instantmesh/owl_1",
    "outputs/rendered_init_images/owl_1",
    "dreambooth/ckpt/base_model/owl_1_text",
    "dreambooth/ckpt/reference_model_elevation_rand/owl_1",
    "dreambooth/data/data_rgb/owl_1",
    "dreambooth/data/img2img_20views/owl_1_text",
    "logs/owl_1.txt",
]


def forbidden_fragments():
    """Each protected destination as it could appear in a command.

    Stage III commands run with cwd=./dreambooth, so they spell those paths without the
    `dreambooth/` prefix; checking only the repo-relative form would miss every one.
    """
    fragments = set()
    for path in PROTECTED_DESTINATIONS:
        fragments.add(path)
        if path.startswith("dreambooth/"):
            fragments.add(path[len("dreambooth/"):])
    return sorted(fragments)


def args_for(*extra):
    return build_arg_parser().parse_args([
        "--port", "7000",
        "--test_img_dir", "data/concept_images/elevation_20",
        "--input_image_elevation_offset", "20",
        "--seed", "42",
        *extra,
    ])


def keyed_args(*extra):
    """The milestone-6 1024 arm, with milestone 5's --task_name to make collisions live."""
    return args_for(
        "--coarse_3d_backend", "instantmesh",
        "--prior_key", KEY,
        "--task_name", "instantmesh",
        "--log_root", "./logs/milestone6-1024",
        *extra,
    )


def keyed_commands(*extra, **kwargs):
    return pipeline_commands(IMAGE, ["0"], keyed_args(*extra), **kwargs)


# --- the key itself ------------------------------------------------------------------

def test_prior_key_defaults_to_none_meaning_obj_name():
    assert args_for().prior_key is None
    assert prior_key_for(OBJ, args_for()) == OBJ
    assert prior_key_for(OBJ, args_for("--prior_key", KEY)) == KEY


def test_split_image_name_keeps_the_clipdrop_suffix_separate():
    assert split_image_name("owl_1.png") == ("owl_1", "")
    assert split_image_name("owl_1_clipdrop-background-removal.png") == (
        "owl_1", "_clipdrop-background-removal")


# --- the destinations ----------------------------------------------------------------

def test_no_command_references_a_protected_baseline_path():
    cmds = keyed_commands(resume_ckpt_path="CKPT", resume_config="CONFIG")
    scanned = dict(cmds)
    scanned["_log_path"] = pipeline_log_path(IMAGE, keyed_args())
    scanned["_stage4_output_dir"] = stage4_output_dir(IMAGE, keyed_args())
    assert len(cmds) >= 9, f"the builder is not covering every command: {sorted(cmds)}"
    for name, cmd in scanned.items():
        for fragment in forbidden_fragments():
            assert fragment not in cmd, f"{name} writes to protected {fragment}:\n{cmd}"


def test_train_concept_and_train_init_both_carry_the_key():
    """run_train_concept.sh's $1 sets OUTPUT_DIR *and* --resume_from_checkpoint under
    ckpt/base_model/$1_text. Unkeyed, Stage III resumes from and overwrites the 9.0 GB
    baseline concept prior. This is the omission the earlier enumeration made."""
    cmds = keyed_commands()
    for script in ("scripts/run_train_init.sh", "scripts/run_train_concept.sh"):
        matching = [c for c in cmds.values() if script in c]
        assert len(matching) == 1, f"{script} should be built exactly once"
        cmd = matching[0]
        assert f"{script} {KEY} " in cmd, f"{script} first arg is not the key:\n{cmd}"
        assert f"{script} {OBJ} " not in cmd


def test_dreambooth_destinations_all_use_the_key():
    cmds = keyed_commands()
    joined = "\n".join(cmds.values())
    for destination in (
        f"./data/data_rgb/{KEY}",
        f"./data/img2img_20views/{KEY}_text/checkpoint-150_strength50",
        f"./ckpt/reference_model_elevation_rand/{KEY}",
        f"../outputs/rendered_init_images/{KEY}/save/it5000-test",
    ):
        assert destination in joined, f"missing keyed destination {destination}"


def test_remove_optimizer_selects_by_the_key_not_obj_name():
    """run_remove_optimizer.py selects with startswith(args.obj_name) and breaks on the
    first match, and with --remove_ckpt it rmtree()s what it finds. Given `owl_1` it
    would delete the baseline's prior."""
    cmds = keyed_commands()
    for cmd in cmds.values():
        for occurrence in cmd.split("run_remove_optimizer.py ")[1:]:
            assert occurrence.startswith(f"--obj_name {KEY} "), occurrence


def test_render_init_images_writes_under_the_key():
    cmd = keyed_commands()["render_init_images"]
    assert f"scripts/run_render_init_images.sh {KEY} " in cmd


def test_log_file_is_written_under_the_key():
    """logs/owl_1.txt is protected and run.py opens its log with mode "w"; it has already
    destroyed the baseline's Stage IV log once."""
    assert pipeline_log_path(IMAGE, keyed_args()).endswith(f"/{KEY}.txt")
    assert pipeline_log_path(IMAGE, args_for()).endswith(f"/{OBJ}.txt")


# --- the sources ---------------------------------------------------------------------

def test_prompt_derives_from_obj_name_not_the_key():
    cmds = keyed_commands()
    for name in ("train_init", "train_concept", "optimization"):
        cmd = cmds[name]
        assert 'a 3d model of sks owl"' in cmd, f"{name}: {cmd}"
        assert "instantmesh1024 owl" not in cmd, f"{name} prompt carries the key: {cmd}"
    assert 'a 3d model of owl, in the style of sks"' in cmds["train_reference"]
    assert 'a 3d model of owl, in the style of sks"' in cmds["optimization"]


def test_concept_image_lookup_uses_obj_name():
    """run_move_data_here.py matches f.startswith(obj_name) against data/concept_images.
    The key matches nothing there and the failure is silent."""
    cmd = keyed_commands()["train_init"]
    move = cmd.split("python run_move_data_here.py ")[1].split(";")[0]
    assert f"--obj_name {OBJ} " in move + " ", move
    assert f"--dest_name {KEY}" in move, move
    assert f"--obj_name {KEY}" not in move, move
    assert "--test_img_dir data/concept_images/elevation_20" in move, move


def test_views_root_follows_the_backend():
    assert views_root_for_backend("wonder3d") == "../Wonder3D/outputs/cropsize-192-cfg3.0"
    assert views_root_for_backend("instantmesh") == "../Wonder3D/outputs/instantmesh-ortho"
    assert views_root_for_backend("wonder3d") == DEFAULT_VIEWS_ROOT
    with pytest.raises(ValueError):
        views_root_for_backend("wonder9000")

    instantmesh = keyed_commands()["train_init"]
    assert "--views_root ../Wonder3D/outputs/instantmesh-ortho" in instantmesh
    assert "cropsize-192-cfg3.0" not in instantmesh

    wonder3d = pipeline_commands(
        IMAGE, ["0"], args_for("--prior_key", KEY))["train_init"]
    assert "instantmesh-ortho" not in wonder3d


def test_views_root_can_be_overridden_for_a_second_arm():
    """Both milestone-6 arms share one backend and one coarse-3D checkpoint and differ
    only in the resolution of the views their priors train on, so the backend alone
    cannot name the directory."""
    assert views_root_for(args_for()) == DEFAULT_VIEWS_ROOT
    assert views_root_for(args_for("--coarse_3d_backend", "instantmesh")) \
        == "../Wonder3D/outputs/instantmesh-ortho"
    cmd = keyed_commands("--views_root", "../Wonder3D/outputs/instantmesh-ortho-256")[
        "train_init"]
    assert "--views_root ../Wonder3D/outputs/instantmesh-ortho-256" in cmd
    assert "--views_root ../Wonder3D/outputs/instantmesh-ortho " not in cmd


def test_train_reference_second_arg_stays_obj_name():
    """$2 resolves ../data/reference_models/renderings/elevation_rand/$2 -- a real
    directory named `owl`. $1 is dead in that script; $9 carries OUTPUT_DIR."""
    cmd = keyed_commands()["train_reference"]
    positional = cmd.split("scripts/run_train_reference.sh ")[1].split()
    assert positional[0] == KEY
    assert positional[1] == "owl"


def test_test_img_dir_is_never_rewritten_by_the_key():
    for name, cmd in keyed_commands(resume_ckpt_path="C", resume_config="G").items():
        for occurrence in cmd.split("--test_img_dir ")[1:]:
            assert occurrence.split()[0].rstrip(";") == "data/concept_images/elevation_20", name
        assert "concept_images/instantmesh1024" not in cmd, name


# --- stage IV, export, resume ---------------------------------------------------------

def test_export_and_resume_paths_carry_the_key():
    """With a --task_name colliding with milestone 5's, an unkeyed export block finds the
    existing mesh, prints "owl_1 mesh was already exported! skip!" and returns milestone
    5's mesh as milestone 6's -- and run_bash() swallows the rest."""
    args = keyed_args()
    assert stage4_output_dir(IMAGE, args) == f"./outputs/instantmesh/{KEY}"

    resume_base = stage4_output_dir(IMAGE, args)
    cmds = keyed_commands(
        resume_ckpt_path=os.path.join(resume_base, "ckpts", "epoch=0-step=5000.ckpt"),
        resume_config=os.path.join(resume_base, "configs", "parsed.yaml"))

    export = cmds["export_mesh"]
    assert f"scripts/run_export_mesh.sh  {KEY} " in export
    assert f"./outputs/instantmesh/{KEY}/ckpts/" in export

    resume = cmds["optimization_resume"]
    assert f"scripts/run_optimization_resume.sh {KEY} " in resume
    assert f"./outputs/instantmesh/{KEY} " in resume


def test_optimization_tag_is_the_key():
    """run_optimization.sh's $1 becomes tag=, both DreamBooth ckpt paths, and -- via
    themestation.py recovering it from get_save_dir() -- both contextual-loss lookups."""
    cmd = keyed_commands()["optimization"]
    assert f"scripts/run_optimization.sh {KEY} owl " in cmd
    assert "exp/mesh-ortho-instantmesh-owl_1/ckpts/" in cmd  # the shared coarse fit, read-only


# --- the regression guard -------------------------------------------------------------

# Produced by evaluating the command f-strings of run.py at commit 5589d49 verbatim
# (extracted from `git show HEAD:run.py`, not retyped), with obj_name="owl_1",
# gpu_ids=["0"], the wonder3d backend, task_name="demo", port 7000, seed 42,
# elevation 20. The runs of spaces are the real line-continuation artefacts.
TODAYS_COMMANDS = {
    'multi_view': 'sh run_mv.sh owl_1 0 ../data/concept_images/elevation_20/owl_1.png 42',
    'coarse3d': 'sh run_coarse3d.sh owl_1 0 7000',
    'coarse3d_video': 'sh scripts/run_coarse3d_video.sh owl_1 ./Wonder3D/instant-nsr-pl/exp/mesh-ortho-owl_1/ckpts/epoch=0-step=5000.ckpt 0 configs/theme-station-render.yaml 20',
    'render_init_images': 'sh scripts/run_render_init_images.sh owl_1 ./Wonder3D/instant-nsr-pl/exp/mesh-ortho-owl_1/ckpts/epoch=0-step=5000.ckpt 0 configs/theme-station-render.yaml 20',
    'train_init': 'python run_move_data_here.py --obj_name owl_1 --test_img_dir data/concept_images/elevation_20;                         sh scripts/run_train_init.sh owl_1 "a 3d model of sks owl" ../outputs/rendered_init_images/owl_1/save/it5000-test 0 0  7000 "2e-6" 42',
    'train_concept': 'sh scripts/run_train_concept.sh owl_1 "a 3d model of sks owl" "0" "0" 7000 "2e-6" 42;                     python run_remove_optimizer.py --obj_name owl_1 --dreambooth_type base_model; ',
    'train_reference': 'sh scripts/run_train_reference.sh owl_1 owl "a 3d model of owl, in the style of sks" "0" "0" 7000 ./data/data_rgb/owl_1 ./data/img2img_20views/owl_1_text/checkpoint-150_strength50 ./ckpt/reference_model_elevation_rand/owl_1 2e-6 42;                     python run_remove_optimizer.py --obj_name owl_1 --dreambooth_type reference_model; ',
    'optimization': 'sh scripts/run_optimization.sh owl_1 owl ./Wonder3D/instant-nsr-pl/exp/mesh-ortho-owl_1/ckpts/epoch=0-step=5000.ckpt "a 3d model of sks owl" "a 3d model of owl, in the style of sks" "0" "demo" theme-station-optimization.yaml 20;',
    'optimization_resume': 'sh scripts/run_optimization_resume.sh owl_1 owl ./outputs/demo/owl_1 "a 3d model of sks owl" "a 3d model of owl, in the style of sks" "0" "demo" theme-station-optimization.yaml 20;',
    'remove_dreambooth_ckpt': 'python run_remove_optimizer.py --obj_name owl_1 --dreambooth_type base_model --remove_ckpt;                         python run_remove_optimizer.py --obj_name owl_1 --dreambooth_type reference_model --remove_ckpt;',
    'export_mesh': 'sh scripts/run_export_mesh.sh  owl_1 "./outputs/demo/owl_1/ckpts/epoch=0-step=5000.ckpt" "./outputs/demo/owl_1/configs/parsed.yaml"  "theme-station-optimization.yaml" "demo" "0";',
}


def test_default_prior_key_reproduces_current_commands():
    """prior_key=None on the wonder3d backend must be byte-identical to today's pipeline.
    The baseline is one `python run.py` away from being re-runnable; nothing about it
    may move because milestone 6 needed a second name."""
    args = args_for("--task_name", "demo")
    base = stage4_output_dir(IMAGE, args)
    cmds = pipeline_commands(
        IMAGE, ["0"], args,
        resume_ckpt_path=os.path.join(base, "ckpts", "epoch=0-step=5000.ckpt"),
        resume_config=os.path.join(base, "configs", "parsed.yaml"))
    assert set(cmds) == set(TODAYS_COMMANDS), (
        f"extra: {sorted(set(cmds) - set(TODAYS_COMMANDS))}, "
        f"missing: {sorted(set(TODAYS_COMMANDS) - set(cmds))}")
    for name, expected in TODAYS_COMMANDS.items():
        assert cmds[name] == expected, f"{name} changed:\n  now: {cmds[name]!r}\n  was: {expected!r}"


def test_default_prior_key_keeps_the_baseline_log_and_output_paths():
    args = args_for("--task_name", "demo")
    assert pipeline_log_path(IMAGE, args) == os.path.join("./logs", "owl_1.txt")
    assert stage4_output_dir(IMAGE, args) == "./outputs/demo/owl_1"


def test_instantmesh_views_into_the_baseline_destination_is_refused():
    """The one combination that silently destroys data: non-Wonder3D training views
    written into the baseline's own data_rgb/ckpt directories. Refuse, do not warn --
    run_bash() swallows exit codes, so a warning would not be seen."""
    with pytest.raises(ValueError, match="prior_key"):
        pipeline_commands(IMAGE, ["0"], args_for(
            "--coarse_3d_backend", "instantmesh", "--train_dreambooth"))
    # stage 2 only, no Stage III: nothing writes to a prior directory, so it is allowed.
    pipeline_commands(IMAGE, ["0"], args_for(
        "--coarse_3d_backend", "instantmesh", "--get_coarse_3d"))


def test_run_batch_forwards_the_prior_key_and_views_root_to_each_child():
    from run import batch_child_options
    options = batch_child_options(args_for(
        "--train_dreambooth", "--prior_key", KEY, "--views_root", "../some/views"))
    assert f"--prior_key {KEY}" in options
    assert "--views_root ../some/views" in options
    plain = batch_child_options(args_for("--train_dreambooth"))
    assert "--prior_key" not in plain and "--views_root" not in plain


# --- run_pipe()'s own disk probes ------------------------------------------------------
#
# The builder owns every command string, but run_pipe still hand-writes four paths it
# probes with os.path.exists to decide what to skip, and those must agree with the
# builder. Asserting on the builder cannot see them. The worst of the four is the export
# block's: outputs/instantmesh/owl_1/save/it5000-export exists on disk right now, so an
# unkeyed probe there prints "mesh was already exported! skip!" and hands back milestone
# 5's mesh as milestone 6's, with run_bash() swallowing any complaint. The next worst is
# the concept-prior probe: unkeyed, the baseline's checkpoint-300 exists, Stage III skips
# both train_init and train_concept, and the reference prior then trains against a
# data_rgb/{key} that was never populated.
#
# So drive the real run_pipe() with every side effect stubbed and scan what it probes.

KEYED_STAGE_FLAGS = [
    "--get_multi_view", "--get_coarse_3d", "--train_dreambooth",
    "--get_optim_3d", "--remove_dreambooth_ckpt", "--export_mesh",
]

# (cd stack, builder command name) in issue order.
EXPECTED_PIPELINE = [
    (("./Wonder3D",), "multi_view"),
    ((), "instantmesh_mesh"),
    ((), "coarse3d"),
    ((), "coarse3d_video"),
    ((), "render_init_images"),
    (("./dreambooth",), "train_init"),
    (("./dreambooth",), "train_concept"),
    (("./dreambooth",), "train_reference"),
    ((), "optimization"),
    (("./dreambooth",), "remove_dreambooth_ckpt"),
    ((), "export_mesh"),
]


def trace_run_pipe(argv, image_name=IMAGE, gpu_ids=("0",)):
    """Drive the real run_pipe() with every side effect stubbed out.

    Returns (issued, probed): issued is [(cd stack, command string)], probed is every
    path run_pipe handed to os.path.exists. Nothing reaches a GPU, a subprocess or any
    path outside the --log_root the caller passes.

    The exists policy is deliberately key-blind -- it answers from the path string alone
    -- so a probe written against the wrong name is still recorded verbatim and the
    protected-path scan can see it. Nothing is "already done" except the Stage IV
    checkpoint and config the export block needs, so every stage emits its command.

    os.path.exists, os.listdir and os.makedirs are restored in a finally block rather
    than through monkeypatch, because they must be back in place before pytest renders a
    failure. os.makedirs has to be stubbed as well: with exists() answering False,
    run_pipe's stage-1 branch calls makedirs("./outputs/cropsize-192-cfg3.0") with no
    exist_ok, which would both write into the repo and raise on the second test.
    """
    import run as run_module

    issued, probed, stack = [], [], []

    class FakeCd:
        def __init__(self, new_path):
            self.new_path = new_path

        def __enter__(self):
            stack.append(self.new_path)

        def __exit__(self, *exc):
            stack.pop()

    def fake_run_bash(bash_args, logger=None):
        for command in bash_args:
            issued.append((tuple(stack), command))

    class FakeSubprocess:
        @staticmethod
        def check_output(*a, **k):
            return b"/stub"

    def fake_exists(path):
        probed.append(str(path))
        return (
            str(path).startswith("./outputs/")
            and str(path).endswith("ckpts/epoch=0-step=5000.ckpt")
        ) or str(path).endswith("configs/parsed.yaml")

    saved = (run_module.cd, run_module.run_bash, run_module.subprocess,
             os.path.exists, os.listdir, os.makedirs)
    run_module.cd = FakeCd
    run_module.run_bash = fake_run_bash
    run_module.subprocess = FakeSubprocess
    os.path.exists = fake_exists
    os.listdir = lambda p: []
    os.makedirs = lambda *a, **k: None
    try:
        args = run_module.build_arg_parser().parse_args(list(argv))
        run_module.run_pipe(list(gpu_ids), image_name, args)
    finally:
        (run_module.cd, run_module.run_bash, run_module.subprocess,
         os.path.exists, os.listdir, os.makedirs) = saved
    return issued, probed


def test_run_pipe_issues_the_built_commands_and_probes_only_keyed_paths(tmp_path):
    argv = [
        "--port", "7000",
        "--test_img_dir", "data/concept_images/elevation_20",
        "--input_image_elevation_offset", "20",
        "--seed", "42",
        "--coarse_3d_backend", "instantmesh",
        "--prior_key", KEY,
        # milestone 5's own task name, so outputs/instantmesh/owl_1 is a live collision
        "--task_name", "instantmesh",
        "--log_root", str(tmp_path),
    ] + KEYED_STAGE_FLAGS
    issued, probed = trace_run_pipe(argv)

    args = build_arg_parser().parse_args(argv)
    base = stage4_output_dir(IMAGE, args)
    cmds = pipeline_commands(
        IMAGE, ["0"], args,
        resume_ckpt_path=os.path.join(base, "ckpts", "epoch=0-step=5000.ckpt"),
        resume_config=os.path.join(base, "configs", "parsed.yaml"))
    name_of = {command: name for name, command in cmds.items()}

    assert [(cwd, name_of.get(c, c)) for cwd, c in issued] == EXPECTED_PIPELINE
    assert (tmp_path / f"{KEY}.txt").is_file(), "the log is not written under the key"

    assert len(probed) >= 7, f"run_pipe probed almost nothing: {probed}"
    for path in probed:
        for fragment in forbidden_fragments():
            assert fragment not in path, f"run_pipe probes protected {fragment}: {path}"


def test_run_pipe_unkeyed_still_probes_the_baselines_own_paths(tmp_path):
    """The mirror image of the test above, and the reason it has teeth: with no key the
    four probes must still resolve to the baseline's own directories. Hardcoding the key
    into a probe, or dropping a probe entirely, passes the keyed test and fails here."""
    argv = [
        "--port", "7000",
        "--test_img_dir", "data/concept_images/elevation_20",
        "--input_image_elevation_offset", "20",
        "--seed", "42",
        "--task_name", "demo",
        "--log_root", str(tmp_path),
    ] + KEYED_STAGE_FLAGS
    _, probed = trace_run_pipe(argv)

    for expected in (
        "./dreambooth/ckpt/base_model/owl_1_text/checkpoint-300/text_encoder/config.json",
        "./outputs/rendered_init_images/owl_1/save/it5000-test",
        "./ckpt/reference_model_elevation_rand/owl_1/checkpoint-150/text_encoder/config.json",
        "./outputs/demo/owl_1/save/it5000-export/model.obj",
    ):
        assert expected in probed, f"{expected} is no longer probed; probes: {probed}"


# --- the default views root, which lives in two files ---------------------------------

def views_root_default_in_move_data_here():
    """run_move_data_here.py's argparse default for --views_root, read from its source.

    Parsed rather than imported because that module parses argv at import time.
    """
    import ast
    tree = ast.parse(open(MOVE_DATA_HERE).read())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "--views_root"):
            for keyword in node.keywords:
                if keyword.arg == "default":
                    return ast.literal_eval(keyword.value)
    raise AssertionError("--views_root is not declared in run_move_data_here.py")


def test_the_default_views_root_agrees_across_both_files():
    """run.py omits --views_root exactly when it equals run_move_data_here.py's own
    default, and that omission is what keeps the wonder3d baseline's command
    byte-identical. Change either literal alone and the baseline's DreamBooth is pointed
    at a views root that does not exist: os.listdir raises FileNotFoundError, run_bash()
    swallows it, and Stage III proceeds with a data_rgb holding only the concept image."""
    assert views_root_default_in_move_data_here() == DEFAULT_VIEWS_ROOT


# --- run_move_data_here.py, exercised for real ----------------------------------------

def build_move_data_tree(tmp_path, view_names=("rgb_000_front.png", "rgb_000_back.png")):
    """A miniature repo: cwd is `dreambooth`, concept images and both view roots above it."""
    (tmp_path / "data" / "concept_images" / "elevation_20").mkdir(parents=True)
    (tmp_path / "data" / "concept_images" / "elevation_20" / "owl_1.png").write_bytes(b"concept")
    for root, payload in (("cropsize-192-cfg3.0", b"wonder3d"),
                          ("instantmesh-ortho", b"instantmesh")):
        view_dir = tmp_path / "Wonder3D" / "outputs" / root / "owl_1"
        view_dir.mkdir(parents=True)
        for name in view_names:
            (view_dir / name).write_bytes(payload)
        (view_dir / "ignored.txt").write_bytes(b"not a view")
    dreambooth = tmp_path / "dreambooth"
    dreambooth.mkdir()
    return dreambooth


def run_move_data_here(cwd, *extra):
    result = subprocess.run(
        [sys.executable, MOVE_DATA_HERE,
         "--obj_name", OBJ,
         "--test_img_dir", "data/concept_images/elevation_20", *extra],
        cwd=str(cwd), capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_move_data_here_defaults_are_unchanged(tmp_path):
    cwd = build_move_data_tree(tmp_path)
    run_move_data_here(cwd)
    dest = cwd / "data" / "data_rgb" / OBJ
    assert sorted(p.name for p in dest.iterdir()) == [
        "owl_1.png", "rgb_000_back.png", "rgb_000_front.png"]
    assert (dest / "rgb_000_front.png").read_bytes() == b"wonder3d"


def test_move_data_here_writes_to_dest_name_and_reads_the_given_views(tmp_path):
    cwd = build_move_data_tree(tmp_path)
    run_move_data_here(
        cwd, "--dest_name", KEY, "--views_root", "../Wonder3D/outputs/instantmesh-ortho")
    dest = cwd / "data" / "data_rgb" / KEY
    assert sorted(p.name for p in dest.iterdir()) == [
        "owl_1.png", "rgb_000_back.png", "rgb_000_front.png"]
    assert (dest / "rgb_000_front.png").read_bytes() == b"instantmesh"
    assert not (cwd / "data" / "data_rgb" / OBJ).exists(), \
        "the baseline's data_rgb must not be created at all"


def test_move_data_here_copies_the_concept_image_matched_on_obj_name(tmp_path):
    """The destination may be renamed; the source match may not. --obj_name must keep
    matching the concept image filename or data_rgb comes out empty, silently."""
    cwd = build_move_data_tree(tmp_path)
    result = subprocess.run(
        [sys.executable, MOVE_DATA_HERE, "--obj_name", KEY, "--dest_name", KEY,
         "--test_img_dir", "data/concept_images/elevation_20"],
        cwd=str(cwd), capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (cwd / "data" / "data_rgb").exists(), (
        "the key as --obj_name matches no concept image; this is the silent failure the "
        "--dest_name split exists to prevent")


def test_move_data_here_keeps_the_source_filename_in_the_destination(tmp_path):
    """DreamBooth trains on whatever is in the directory, so the concept image keeps its
    own name; only the directory is re-keyed."""
    cwd = build_move_data_tree(tmp_path)
    run_move_data_here(cwd, "--dest_name", KEY)
    assert (cwd / "data" / "data_rgb" / KEY / "owl_1.png").read_bytes() == b"concept"
