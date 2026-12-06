# run 3d-to-3d generation pipeline
# before run, make sure:
#   - generate concept images and remove backgroud, under data/concept_images
#   - render images of reference model, under data/reference_models/renderings/elevation_rand


import os
import argparse
import subprocess


class cd:
    def __init__(self, newPath):
        self.newPath = os.path.expanduser(newPath)

    def __enter__(self):
        self.savedPath = os.getcwd()
        os.chdir(self.newPath)

    def __exit__(self, etype, value, traceback):
        os.chdir(self.savedPath)


def run_bash(bash_args, logger=None):
    process = subprocess.Popen(
        bash_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=True,
    )

    while True:
        if process.poll() is not None:
            break

        output = process.stdout.readline().decode("utf-8")
        print(output, end="")
        if logger is not None:
            logger.write(output)
            logger.flush()


INSTANTMESH_ENV_BIN = "~/miniforge3/envs/themestation/bin"


def instantmesh_coarse3d_command(obj_name, suffix, gpu, port, mesh_path,
                                 env_bin=INSTANTMESH_ENV_BIN):
    """The shell command for the instantmesh coarse-3D stage (render views + NeuS fit).

    Built here rather than inline so it can be asserted on without running anything;
    a shell string assembled in Python is the one kind of code no import check catches.

    `bash`, not `sh`: scripts/run_coarse3d_instantmesh.sh uses `set -o pipefail`, and
    /bin/sh is dash on this machine, which rejects that option and kills the script in
    milliseconds -- which run_bash() then reports as success, because it never looks at
    the return code. The script's shebang is #!/bin/bash.

    The env's bin directory must LEAD $PATH, not just supply PYTHON: nerfacc JIT-compiles
    CUDA at import time with the first nvcc on PATH, and /usr/bin/nvcc rejects sm_120.
    """
    themestation_bin = os.path.expanduser(env_bin)
    return (
        f"PATH={themestation_bin}:$PATH PYTHON=python "
        f"bash scripts/run_coarse3d_instantmesh.sh "
        f"{obj_name}{suffix} {gpu} {port} {os.path.abspath(mesh_path)}"
    )
    
def crm_coarse3d_command(obj_name, suffix, gpu, port, mesh_path,
                         env_bin=INSTANTMESH_ENV_BIN):
    """The shell command for the CRM coarse-3D stage (render views + NeuS fit)."""
    themestation_bin = os.path.expanduser(env_bin)
    return (
        f"PATH={themestation_bin}:$PATH PYTHON=python "
        f"bash scripts/run_coarse3d_crm.sh "
        f"{obj_name}{suffix} {gpu} {port} {os.path.abspath(mesh_path)}"
    )



def batch_child_options(args):
    """The stage flags --run_batch forwards to each per-image child `python run.py`.

    --coarse_3d_backend has to travel with --get_coarse_3d or every batch run silently
    falls back to the wonder3d default, and --prior_key has to travel too or every child
    writes its priors under the plain obj_name -- on top of the baseline's.
    """
    options = ""
    if getattr(args, "prior_key", None):
        options += f"--prior_key {args.prior_key} "
    if getattr(args, "views_root", None):
        options += f"--views_root {args.views_root} "
    if args.get_multi_view:
        options += "--get_multi_view "
    if args.get_coarse_3d:
        options += f"--get_coarse_3d --coarse_3d_backend {args.coarse_3d_backend} "
    if args.train_dreambooth:
        options += "--train_dreambooth "
    if args.get_optim_3d:
        options += "--get_optim_3d "
    if args.resume:
        options += "--resume "
    if args.export_mesh:
        options += "--export_mesh "
    return options


def coarse3d_ckpt_path(obj_name, suffix, backend):
    """Coarse-3D (NeuS) checkpoint for an asset, per backend.

    The two backends use separate experiment directories so the Wonder3D
    baseline is never overwritten.
    """
    if backend == "wonder3d":
        exp = f"mesh-ortho-{obj_name}{suffix}"
    elif backend == "instantmesh":
        exp = f"mesh-ortho-instantmesh-{obj_name}{suffix}"
    elif backend == "crm":
            exp = f"mesh-ortho-crm-{obj_name}{suffix}"
    else:
        raise ValueError(f"unknown coarse 3d backend: {backend!r}")
    return f"./Wonder3D/instant-nsr-pl/exp/{exp}/ckpts/epoch=0-step=5000.ckpt"


DEFAULT_VIEWS_ROOT = "../Wonder3D/outputs/cropsize-192-cfg3.0"
INSTANTMESH_VIEWS_ROOT = "../Wonder3D/outputs/instantmesh-ortho"
DREAMBOOTH_LEARNING_RATE = "2e-6"


def prompts_for(obj_name):
    """(prompt, ref_prompt), derived from the TRUE obj_name, never from the prior key.

    Numeric tokens are dropped, so "owl_1" yields "owl"; a key such as
    "instantmesh1024_owl_1" would yield "instantmesh1024 owl" and poison both priors.
    """
    obj_name_only = " ".join([x for x in obj_name.split("_") if not x.isnumeric()])
    return (
        f"a 3d model of sks {obj_name_only}",
        f"a 3d model of {obj_name_only}, in the style of sks",
    )


def views_root_for_backend(backend):
    """Where DreamBooth's six training views come from, per coarse-3D backend.

    These are a SOURCE that has to switch with the backend. They are copied into
    dreambooth/data/data_rgb/{key} and become the concept prior's training images, so
    leaving them on Wonder3D's diffusion output while calling the result an "InstantMesh"
    prior would train the comparison on the wrong images and still print success.
    """
    if backend == "wonder3d":
        return DEFAULT_VIEWS_ROOT
    if backend == "instantmesh":
        return INSTANTMESH_VIEWS_ROOT
    raise ValueError(f"unknown coarse 3d backend: {backend!r}")


def views_root_for(args):
    """views_root_for_backend(), unless --views_root overrides it.

    The override exists because two arms can share one backend and one coarse-3D
    checkpoint while differing only in the resolution of the views their priors are
    trained on; each needs its own directory of six views.
    """
    if getattr(args, "views_root", None):
        return args.views_root
    return views_root_for_backend(args.coarse_3d_backend)


def split_image_name(image_name):
    """(obj_name, suffix): the true object name, and the clipdrop suffix if present."""
    if "_clipdrop-background-removal.png" in image_name:
        return (
            image_name.split("_clipdrop-background-removal.png")[0],
            "_clipdrop-background-removal",
        )
    return image_name.split(".png")[0], ""


def prior_key_for(obj_name, args):
    """The directory key for everything the pipeline WRITES.

    Separate from obj_name rather than a renamed obj_name because the DreamBooth prompt
    is derived from obj_name by dropping its numeric tokens; an obj_name of
    "owl_1_instantmesh" would silently train both priors on "a 3d model of sks owl
    instantmesh". Sources keep using obj_name, destinations use this.
    """
    return args.prior_key if getattr(args, "prior_key", None) else obj_name


def stage4_output_dir(image_name, args):
    """Stage IV's output directory: outputs/{task_name}/{prior key}.

    Also what the export block and the --resume branch probe. Unkeyed, with a
    --task_name that collides with an earlier run's, the export block finds that run's
    mesh, prints "... mesh was already exported! skip!" and returns it as this run's.
    """
    obj_name, _ = split_image_name(image_name)
    return f"./outputs/{args.task_name}/{prior_key_for(obj_name, args)}"


def pipeline_log_path(image_name, args):
    """The per-object log file. Opened with mode "w", so it is a destination too."""
    obj_name, _ = split_image_name(image_name)
    return os.path.join(args.log_root, f"{prior_key_for(obj_name, args)}.txt")


def reference_prior_dir(prior_key):
    """The reference prior's output directory, relative to ./dreambooth.

    It is both run_train_reference.sh's $9 and the path run_pipe probes to decide
    whether to skip the stage, so the two must not be written out twice.
    """
    return f"./ckpt/reference_model_elevation_rand/{prior_key}"


def instantmesh_mesh_path(obj_name, suffix):
    """InstantMesh names its output after the input file's stem."""
    return os.path.abspath(
        f"./InstantMesh/outputs/instant-mesh-large/meshes/{obj_name}{suffix}.obj"
    )


def pipeline_commands(image_name, gpu_ids, args,
                      resume_ckpt_path=None, resume_config=None):
    """Every shell command run_pipe() can run, as {name: command string}.

    One builder rather than a dozen call sites, because the prior key has to reach a
    dozen positional shell arguments and a hand-enumeration of them already missed
    dreambooth/scripts/run_train_concept.sh -- the one whose $1 sets both OUTPUT_DIR and
    --resume_from_checkpoint under ckpt/base_model/$1_text, i.e. the 9.0 GB baseline
    concept prior. Pure: no disk reads, no subprocess, no mutation, importable from
    tests. The two values that genuinely depend on disk state (the mesh-export resume
    checkpoint and its config) are parameters.

    Three classes of obj_name use are kept apart here:
      - sources stay on obj_name: the Wonder3D multi-view scene name, the coarse-3D
        checkpoint, --test_img_dir, run_move_data_here's --obj_name match, the prompts,
        and run_train_reference.sh's $2 (which resolves a real `owl` directory);
      - backend-dependent sources come from views_root_for_backend();
      - destinations use the prior key, which also moves Stage IV's tag and, through
        threestudio/systems/themestation.py recovering the key from its own save
        directory, both contextual-loss lookups.
    """
    obj_name, suffix = split_image_name(image_name)
    prior_key = prior_key_for(obj_name, args)
    views_root = views_root_for(args)

    if args.train_dreambooth and views_root != DEFAULT_VIEWS_ROOT and prior_key == obj_name:
        raise ValueError(
            f"Stage III would train on {views_root} but write to the "
            f"{obj_name} prior directories, overwriting the Wonder3D baseline's "
            f"concept and reference priors. Pass --prior_key."
        )

    prompt, ref_prompt = prompts_for(obj_name)
    obj_name_no_id = "_".join(obj_name.split("_")[:-1])

    coarse3d_ckpt = coarse3d_ckpt_path(obj_name, suffix, args.coarse_3d_backend)
    config_path = f"configs/theme-station-render.yaml"
    yaml = f"theme-station-optimization.yaml"
    learning_rate = DREAMBOOTH_LEARNING_RATE

    round_1_rendering_path = (
        f"../outputs/rendered_init_images/{prior_key}/save/it5000-test"
    )
    variation_image_dir = f"./data/data_rgb/{prior_key}"
    pseudo_image_dir = (
        f"./data/img2img_20views/{prior_key}_text/checkpoint-150_strength50"
    )
    ref_db_dir = reference_prior_dir(prior_key)

    # Both flags are omitted when they would restate run_move_data_here.py's own
    # defaults, so the Wonder3D baseline's command stays byte-identical.
    move_data_opts = ""
    if prior_key != obj_name:
        move_data_opts += f" --dest_name {prior_key}"
    if views_root != DEFAULT_VIEWS_ROOT:
        move_data_opts += f" --views_root {views_root}"

    cmds = {}

    # 1. wonder3d multi-view diffusion
    mv_image_path = f"../{args.test_img_dir}/{image_name}"
    cmds["multi_view"] = (
        f"sh run_mv.sh {obj_name}{suffix} {gpu_ids[0]} {mv_image_path} {args.seed}"
    )

    # 2. coarse 3D
    if args.coarse_3d_backend == "instantmesh":
        abs_image_path = os.path.abspath(f"{args.test_img_dir}/{image_name}")
        cmds["instantmesh_mesh"] = (
            f"cd InstantMesh && CUDA_VISIBLE_DEVICES={gpu_ids[0]} "
            f"~/miniforge3/envs/instantmesh/bin/python run.py "
            f"configs/instant-mesh-large.yaml {abs_image_path} --export_texmap"
        )
        cmds["coarse3d"] = instantmesh_coarse3d_command(
            obj_name, suffix, gpu_ids[0], args.port,
            instantmesh_mesh_path(obj_name, suffix))
    else:
        cmds["coarse3d"] = (
            f"sh run_coarse3d.sh {obj_name}{suffix} {gpu_ids[0]} {args.port}"
        )
    cmds["coarse3d_video"] = (
        f"sh scripts/run_coarse3d_video.sh {obj_name} {coarse3d_ckpt} {gpu_ids[0]} {config_path} {args.input_image_elevation_offset}"
    )

    # 3. concept prior and reference prior
    cmds["render_init_images"] = (
        f"sh scripts/run_render_init_images.sh {prior_key} {coarse3d_ckpt} {gpu_ids[0]} {config_path} {args.input_image_elevation_offset}"
    )
    # The runs of whitespace below are the original f-strings' line continuations,
    # preserved verbatim so an unkeyed run reproduces today's commands byte for byte.
    cmds["train_init"] = (
        f'python run_move_data_here.py --obj_name {obj_name}{move_data_opts} --test_img_dir {args.test_img_dir}; \
                        sh scripts/run_train_init.sh {prior_key} "{prompt}" {round_1_rendering_path} {",".join(gpu_ids)} {gpu_ids[0]}  {args.port} "{learning_rate}" {args.seed}'
    )
    cmds["train_concept"] = (
        f'sh scripts/run_train_concept.sh {prior_key} "{prompt}" "{",".join(gpu_ids)}" "{gpu_ids[0]}" {args.port} "{learning_rate}" {args.seed}; \
                    python run_remove_optimizer.py --obj_name {prior_key} --dreambooth_type base_model; '
    )
    cmds["train_reference"] = (
        f'sh scripts/run_train_reference.sh {prior_key} {obj_name_no_id} "{ref_prompt}" "{",".join(gpu_ids)}" "{gpu_ids[0]}" {args.port} {variation_image_dir} {pseudo_image_dir} {ref_db_dir} {learning_rate} {args.seed}; \
                    python run_remove_optimizer.py --obj_name {prior_key} --dreambooth_type reference_model; '
    )

    # 4. reference-informed 3D asset modeling
    cmds["optimization"] = (
        f'sh scripts/run_optimization.sh {prior_key} {obj_name_no_id} {coarse3d_ckpt} "{prompt}" "{ref_prompt}" "{gpu_ids[0]}" "{args.task_name}" {yaml} {args.input_image_elevation_offset};'
    )
    cmds["optimization_resume"] = (
        f'sh scripts/run_optimization_resume.sh {prior_key} {obj_name_no_id} {stage4_output_dir(image_name, args)} "{prompt}" "{ref_prompt}" "{gpu_ids[0]}" "{args.task_name}" {yaml} {args.input_image_elevation_offset};'
    )
    remove_ckpt_state = "--remove_ckpt"
    cmds["remove_dreambooth_ckpt"] = (
        f"python run_remove_optimizer.py --obj_name {prior_key} --dreambooth_type base_model {remove_ckpt_state}; \
                        python run_remove_optimizer.py --obj_name {prior_key} --dreambooth_type reference_model {remove_ckpt_state};"
    )

    # 5. mesh export
    if resume_ckpt_path is not None:
        cmds["export_mesh"] = (
            f'sh scripts/run_export_mesh.sh  {prior_key} "{resume_ckpt_path}" "{resume_config}"  "{yaml}" "{args.task_name}" "{gpu_ids[0]}";'
        )

    return cmds


def run_pipe(gpu_ids, image_name, args):
    obj_name, suffix = split_image_name(image_name)
    prior_key = prior_key_for(obj_name, args)
    prompt, ref_prompt = prompts_for(obj_name)
    cmds = pipeline_commands(image_name, gpu_ids, args)

    print(f"obj_name: {obj_name}")
    print(f"prior key (destination directories): {prior_key}")
    print(f"views root (dreambooth training views): {views_root_for(args)}")

    logfile_name = pipeline_log_path(image_name, args)
    os.makedirs(args.log_root, exist_ok=True)
    logfile = open(logfile_name, "w")

    # 1. run wonder3d to generate multi-view images
    if args.get_multi_view:
        print("get multi-view!")
        with cd("./Wonder3D"):
            out = subprocess.check_output("pwd")
            print(f"enter {out}")

            if not os.path.exists("./outputs/cropsize-192-cfg3.0"):
                os.makedirs("./outputs/cropsize-192-cfg3.0")

            if image_name.split(".png")[0] in os.listdir(
                "./outputs/cropsize-192-cfg3.0"
            ):
                print(f"multi-view of {obj_name} exits, skip!")
            else:
                run_bash([cmds["multi_view"]], logfile)

                print(f"Multi-view images of {obj_name} generated!")

    # 2. generate initial 3D model (backend: wonder3d or instantmesh)
    if args.get_coarse_3d:
        coarse_3d_dir = coarse3d_ckpt_path(obj_name, suffix, args.coarse_3d_backend)
        if os.path.exists(coarse_3d_dir):
            print("coarse 3d exist, skip!")
        else:
            print("get coarse 3D!")
            if args.coarse_3d_backend == "instantmesh":
                # NOTE: --get_multi_view is not required by this backend; Wonder3D's
                # 6-view diffusion is exactly what InstantMesh replaces.
                mesh_path = instantmesh_mesh_path(obj_name, suffix)
                if os.path.exists(mesh_path):
                    print("instantmesh mesh exist, skip!")
                else:
                    print("generate mesh with instantmesh!")
                    run_bash([cmds["instantmesh_mesh"]], logfile)
                    print(f"InstantMesh mesh of {obj_name} generated!")

                run_bash([cmds["coarse3d"]], logfile)
                print(f"Coarse3D model of {obj_name} generated!")
            elif args.coarse_3d_backend == "crm":
                            crm_out_dir = os.path.abspath(
                                f"./outputs/crm/{obj_name}{suffix}")
                            mesh_path = os.path.abspath(
                                f"{crm_out_dir}/{obj_name}{suffix}.obj"
                            )
                            if os.path.exists(mesh_path):
                                print("crm mesh exist, skip!")
                            else:
                                print("generate mesh with crm!")
                                os.makedirs(crm_out_dir, exist_ok=True)
                                image_path = os.path.abspath(f"{args.test_img_dir}/{image_name}")
                                repo_root = os.path.abspath(".")
                                mesh_args = [
                                    f"cd CRM && HF_HOME={repo_root}/crm_weights "
                                    f"CUDA_VISIBLE_DEVICES={gpu_ids[0]} "
                                    f"~/miniforge3/envs/crm/bin/python run.py "
                                    f"--inputdir {image_path} --outdir {crm_out_dir}"
                                ]
                                run_bash(mesh_args, logfile)
                                
                                generated_objs = [
                                    os.path.join(root, f)
                                    for root, _, files in os.walk(crm_out_dir)
                                    for f in files if f.endswith(".obj")
                                ]
                                if generated_objs and not os.path.exists(mesh_path):
                                    os.replace(generated_objs[0], mesh_path)
                                print(f"CRM mesh of {obj_name} generated!")
            
                            coarse3d_args = [
                                crm_coarse3d_command(
                                    obj_name, suffix, gpu_ids[0], args.port, mesh_path)
                            ]
                            run_bash(coarse3d_args, logfile)
                            print(f"Coarse3D model of {obj_name} generated!")
            else:
                with cd("./Wonder3D/instant-nsr-pl"):
                    run_bash([cmds["coarse3d"]], logfile)

                    print(f"Coarse3D model of {obj_name} generated!")

            # render coarse3D videos
            run_bash([cmds["coarse3d_video"]], logfile)

            print(f"video of coarse 3d {obj_name} generated!")

    # 3. learn concept prior and reference prior
    if args.train_dreambooth:
        # train init dreambooth and perform img2img to obtain pseudo multi-view images
        init_db_dir = f"./dreambooth/ckpt/base_model/{prior_key}_text/checkpoint-300/text_encoder/config.json"
        if os.path.exists(init_db_dir):
            print("concept prior has been learned before, skip!")
        else:
            print("train init dreambooth and concept prior!")

            rand_view_dir = (
                f"./outputs/rendered_init_images/{prior_key}/save/it5000-test"
            )
            if os.path.exists(rand_view_dir):
                print("random views exist, skip!")
            else:
                print("get random views of coarse 3d")
                run_bash([cmds["render_init_images"]], logfile)
                print(f"random views of coarse 3d {obj_name} generated!")

            # train init dreambooth
            with cd("./dreambooth"):
                out = subprocess.check_output("pwd")
                print(f"enter {out}")

                print(f"prompt: {prompt}")
                print(f"init_db learning rate={DREAMBOOTH_LEARNING_RATE}")
                run_bash([cmds["train_init"]], logfile)

                print(f"Train initial dreambooth of {obj_name} and perform img2img2!")

            # learn concept prior
            with cd("./dreambooth"):
                out = subprocess.check_output("pwd")
                print(f"enter {out}")

                print(f"prompt: {prompt}")
                print(f"concept prior learning rate={DREAMBOOTH_LEARNING_RATE}")
                run_bash([cmds["train_concept"]], logfile)

                print(f"learn concept prior of {obj_name}!")

        # learn reference prior
        with cd("./dreambooth"):
            out = subprocess.check_output("pwd")
            print(f"enter {out}")

            # reference dreambooth
            ref_db_dir = reference_prior_dir(prior_key)
            if os.path.exists(ref_db_dir + "/checkpoint-150/text_encoder/config.json"):
                print(f"reference prior exist: {ref_db_dir}, skip!")
            else:
                print("learn reference prior!")
                print(f"prompt: {ref_prompt}")
                print(f"reference prior learning rate={DREAMBOOTH_LEARNING_RATE}")
                run_bash([cmds["train_reference"]], logfile)

                print(
                    f"learn reference prior of {obj_name}!"
                )

    # 4. perfrom reference-informed 3d asset modeling to get optimized 3D model
    if args.get_optim_3d:
        print("get optimized 3D!")
        print(f"prompt: {prompt}")
        print(f"ref prompt: {ref_prompt}")
        # 7. start optimization
        if not args.resume:
            run_bash([cmds["optimization"]], logfile)
        else:
            run_bash([cmds["optimization_resume"]], logfile)

        # remove dreambooth ckpt to save memory after inference
        if args.remove_dreambooth_ckpt:
            with cd("./dreambooth"):
                out = subprocess.check_output("pwd")
                print(f"enter {out}")

                run_bash([cmds["remove_dreambooth_ckpt"]], logfile)

                print(f"Dreambooth ckpt of {prior_key} is deleted!")

    if args.export_mesh:
        print(f"export mesh for {prior_key}!")
        # 8. start exporting mesh
        resume_ckpt_base = stage4_output_dir(image_name, args)

        if os.path.exists(
            os.path.join(resume_ckpt_base, "save", "it5000-export", "model.obj")
        ) or os.path.exists(
            os.path.join(resume_ckpt_base, "save", "it10000-export", "model.obj")
        ):
            print(f"{prior_key} mesh was already exported! skip!")
            return

        if os.path.exists(
            os.path.join(resume_ckpt_base, "ckpts", "epoch=0-step=10000.ckpt")
        ):
            resume_ckpt_path = os.path.join(
                resume_ckpt_base, "ckpts", "epoch=0-step=10000.ckpt"
            )
        elif os.path.exists(
            os.path.join(resume_ckpt_base, "ckpts", "epoch=0-step=5000.ckpt")
        ):
            resume_ckpt_path = os.path.join(
                resume_ckpt_base, "ckpts", "epoch=0-step=5000.ckpt"
            )
        else:
            print(f"{prior_key} optim 3D is not generated!")
            return

        assert os.path.exists(os.path.join(resume_ckpt_base, "configs", "parsed.yaml"))
        resume_config = os.path.join(resume_ckpt_base, "configs", "parsed.yaml")

        export_cmds = pipeline_commands(
            image_name, gpu_ids, args,
            resume_ckpt_path=resume_ckpt_path, resume_config=resume_config)
        run_bash([export_cmds["export_mesh"]], logfile)

    print("Finished see {} for logs".format(logfile_name))


def main(gpu_ids, obj_name, args):
    image_root = args.test_img_dir
    assert os.path.exists(image_root)
    print(f"{len(sorted(os.listdir(image_root)))} concept images in {image_root}")
    for image_ix, image in enumerate(sorted(os.listdir(image_root))):
        print(f"process case {image_ix}: {image}")
        if not image.endswith(".png"):
            continue

        if args.run_batch:
            assert args.batch_range is not None
            # only process images with index in batch_range
            if args.batch_range == "all":
                start_ix = 0
                print(image_root)
                end_ix = len(os.listdir(image_root))
                print(f"process all {end_ix} cases")
            else:
                start_ix, end_ix = int(args.batch_range.split(",")[0]), int(
                    args.batch_range.split(",")[1]
                )

            if image in sorted(os.listdir(image_root))[start_ix:end_ix]:
                obj_name = image.split(".png")[0]
                print(f"process obj: {obj_name}")
                if (
                    os.path.exists(
                        os.path.join(
                            stage4_output_dir(image, args),
                            "ckpts",
                            "epoch=0-step=5000.ckpt",
                        )
                    )
                    and not args.resume
                    and not (args.export_mesh and not args.get_optim_3d)
                ):
                    print(f"{obj_name} has been processed before, skip!")
                    continue

                options = batch_child_options(args)

                run_args = [
                    f'python run.py --test_img_dir "{args.test_img_dir}" --obj_name {obj_name} --gpu_ids {args.gpu_ids} {options} --task_name "{args.task_name}" --port {args.port} --remove_dreambooth_ckpt --seed {args.seed};'
                ]
                print(f"run_args:{run_args}")

                run_bash(run_args, logger=None)

                print(f"done obj: {obj_name}")
        else:
            if obj_name is not None and not image.startswith(obj_name):
                continue

            run_pipe(
                gpu_ids,
                image_name=image,
                args=args,
            )


def build_arg_parser():
    """run.py's CLI. A function so tests can pin defaults without running the pipeline."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task_name",
        type=str,
        default=None,
        help="exp dir name",
    )
    parser.add_argument(
        "--obj_name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--prior_key",
        type=str,
        default=None,
        help="directory key for everything this run WRITES: data_rgb, both dreambooth "
             "checkpoint trees, img2img_20views, rendered_init_images, the log file and "
             "Stage IV's tag. Default None means use --obj_name, i.e. today's behaviour. "
             "Sources (the concept image, the reference renderings, the coarse-3D "
             "checkpoint) and the dreambooth prompts keep deriving from --obj_name.",
    )
    parser.add_argument(
        "--views_root",
        type=str,
        default=None,
        help="root holding one subdirectory of six rgb_*.png views per scene, used as "
             "DreamBooth's training images. Default None derives it from "
             "--coarse_3d_backend; pass it when two arms share a backend but need "
             "different view directories (e.g. two render resolutions).",
    )
    parser.add_argument(
        "--test_img_dir",
        type=str,
        default="data/concept_images/elevation_0",
    )
    parser.add_argument(
        "--gpu_ids", type=str, required=False, default="0", help="0,1,2,3"
    )
    parser.add_argument("--seed", type=str, required=False, default=42, help="random seed")
    parser.add_argument("--log_root", type=str, required=False, default='./logs', help="")
    parser.add_argument(
        "--input_image_elevation_offset",
        type=str,
        required=False,
        default=0,
        help="elevation of the object in the input image",
    )
    parser.add_argument("--port", type=int, required=True, help="port")
    parser.add_argument("--get_multi_view", action="store_true")
    parser.add_argument("--get_coarse_3d", action="store_true")
    parser.add_argument(
        "--coarse_3d_backend",
        choices=["wonder3d", "instantmesh", "crm"],
        default="wonder3d",
        help="how the coarse 3D checkpoint is produced",
    )
    parser.add_argument("--train_dreambooth", action="store_true")
    parser.add_argument("--get_optim_3d", action="store_true")
    parser.add_argument("--export_mesh", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--remove_dreambooth_ckpt", action="store_true", help="delete ckpt files to save memeory after inference")
    parser.add_argument(
        "--run_batch", action="store_true", help="run all images under test_img_dir"
    )
    parser.add_argument(
        "--batch_range", type=str, required=False, help="start index,end index, such '0,20', use 'all' will run all images", default='all'
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()

    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES").split(",")
    gpu_ids = [gpu_ids[int(args.gpu_ids.split(",")[0])]]

    if args.test_img_dir.split("_")[-1].isdigit():
        args.input_image_elevation_offset = int(args.test_img_dir.split("_")[-1])

    print(f"CUDA_VISIBLE_DEVICES:{gpu_ids}")
    print(f"gpu_ids:{gpu_ids}")
    print(f"seed:{args.seed}")
    print(f"elevation:{args.input_image_elevation_offset}")

    main(gpu_ids, args.obj_name, args)
