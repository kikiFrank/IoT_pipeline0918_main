"""Read the unified RTSP snapshot and its relative includes."""

import csv
import os
import tomllib


CONFIG_VERSION_FILE = ".pipeline-config-version"


def section_enabled(root, name, default="1"):
    value = str(root.get(name, {}).get("enabled", default)).lower()
    if value not in ("0", "false", "1", "true"):
        raise ValueError(f"{name} enabled must be 0 or 1")
    return value in ("1", "true")


def read_sections(path):
    sections = {}
    section = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1]
            if name in sections:
                raise ValueError(f"{path}:{number}: repeated section [{name}]")
            section = sections[name] = {}
            continue
        key, separator, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if section is None or not separator or not key:
            raise ValueError(f"{path}:{number}: expected section or key=value")
        if key == "include":
            section.setdefault(key, []).append(value)
        elif key in section:
            raise ValueError(f"{path}:{number}: repeated key {key}")
        else:
            section[key] = value
    return sections


def read_model(path):
    model = read_sections(path)
    header = model["model"]
    labels_path = path.parent / header.pop("labels_path")
    if header.pop("labels_format", "text") == "colored_csv":
        with labels_path.open(encoding="utf-8", newline="") as handle:
            labels = [{"id": int(row["id"]), "label": row["label"], "color": row["color"]}
                      for row in csv.DictReader(handle)]
    else:
        labels = labels_path.read_text(encoding="utf-8").splitlines()
    return model, labels


def read_scene(path):
    sections = read_sections(path)
    header = sections["scene"]
    scene = {"roi_xyxy": [float(value) for value in header["roi_xyxy"].split(",")],
             "prompt_version": header["prompt_version"]}
    for side in ("positive", "negative"):
        prompt = sections[side]
        scene[side] = {"text": prompt["text"],
                       "input_ids": [int(value) for value in prompt["input_ids"].split(",")]}
    scene["rule"] = tomllib.loads("\n".join(f"{key} = {value}" for key, value in sections["rule"].items()))
    return header["name"], scene


def read_config_version(path):
    try:
        return (path.parent / CONFIG_VERSION_FILE).read_text(encoding="ascii").strip() or None
    except FileNotFoundError:
        return None


def load_committed_config(path, previous=None):
    version = read_config_version(path)
    if version is None or version == previous:
        return None
    with (path.parent / ".streams-sync.lock").open("rb") as lock:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_RLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
        version = read_config_version(path)
        if version is None or version == previous:
            return None
        config = load_split_config(path)
        with (path.parent / "disabled-cameras.txt").open(encoding="ascii") as disabled:
            config["committed_disabled"] = set(disabled.read().splitlines())
        return version, config


def load_split_config(path):
    root = read_sections(path)
    for name in ("osnet", "tracking"):
        if name not in root:
            continue
        inline = root[name]
        included = {}
        for filename in inline.pop("include", []):
            sections = read_sections(path.parent / filename)
            if sections.keys() != {name}:
                raise ValueError(f"{filename} must contain only [{name}]")
            overlap = included.keys() & sections[name].keys()
            if overlap or "include" in sections[name]:
                raise ValueError(f"{filename}: duplicate parameters or nested include")
            included.update(sections[name])
        root[name] = {**included, **inline}
    disabled_file = path.resolve().parent / "disabled-cameras.txt"
    light_enabled = section_enabled(root, "light")
    siglip_enabled = section_enabled(root, "siglip2")

    def includes(section):
        return (path.parent / filename for filename in root[section]["include"])

    models = {}
    for child in includes("models"):
        if child.stem == "light" and not light_enabled:
            continue
        model, labels = read_model(child)
        models[model["model"]["model_id"]] = (model, labels)

    profiles = {}
    for child in includes("algorithms"):
        if child.stem == "light" and not light_enabled:
            continue
        algorithm = read_sections(child)
        header = algorithm["algorithm"]
        following = header.pop("then", None)
        model, labels = models[algorithm["stage.1"]["model_id"]]
        profile = {"algorithm": algorithm, "model": model, "labels": labels}
        if following is not None and (light_enabled or following != "light1121"):
            profile["then"] = following
        profiles[child.stem] = profile

    profile_by_code = {profile["algorithm"]["algorithm"]["code"]: key
                       for key, profile in profiles.items()}
    for profile in profiles.values():
        if "then" in profile:
            profile["then"] = profile_by_code[profile["then"]]

    cameras = {}
    dormant_cameras = {}
    camera_order = []
    for child in includes("streams"):
        sections = read_sections(child)
        stream, inference = sections["stream"], sections["inference"]
        camera_id = stream.pop("camera_id")
        enabled = stream.get("enabled", "1") != "0"
        if not enabled and (not disabled_file.is_file() or not stream.get("rtsp_url")):
            continue
        if camera_id in cameras or camera_id in dormant_cameras:
            raise ValueError(f"{child}: repeated camera ID {camera_id}")
        camera = {"source": stream.pop("rtsp_url"), "stream": stream, "inference": inference,
                  "input_version": stream.pop("input_version", "")}
        if "algorithm" in inference:
            code = inference.pop("algorithm")
            if code == "light1121" and not light_enabled:
                raise ValueError(f"{camera_id} uses Light as its primary algorithm while Light is disabled")
            camera["cnn"] = profile_by_code[code]
        if "scenes" in inference:
            scenes = inference.pop("scenes")
            if siglip_enabled:
                camera["scenes"] = [name.strip() for name in scenes.split(",")]
        camera_order.append(camera_id)
        (cameras if enabled else dormant_cameras)[camera_id] = camera

    siglip = {"enabled": "0", "scenes": {}}
    if siglip_enabled:
        encoder_path, = includes("siglip2")
        siglip = read_sections(encoder_path)["model"]
        siglip["scenes"] = dict(read_scene(child) for child in includes("scenes"))
    runtime = root["runtime"]
    for key in ("startup_timeout_seconds", "cnn_progress_timeout_seconds", "scene_progress_timeout_seconds"):
        runtime[key] = int(runtime[key])
    settings = {name: root[name] for name in ("global", "timemux", "annotated_media", "frame_cache")}
    cnn = {"settings": settings, "profiles": profiles}
    if root.get("face", {}).get("enabled") == "1":
        face_settings = dict(root["face"])
        model_path = path.parent / face_settings.pop("include")[0]
        cnn["face"] = read_sections(model_path)
        settings["face"] = face_settings
    decode = {name.removeprefix("decode."): values for name, values in root.items()
              if name.startswith("decode.")}
    cnn["decode"] = decode
    profiles_path = path.parent / "profile_slots.toml"
    slot_profiles = {}
    if profiles_path.is_file():
        with profiles_path.open("rb") as handle:
            slot_profiles = tomllib.load(handle)["profiles"]
    return {"runtime": runtime, "cnn": cnn,
            **{name: root[name] for name in ("adaface", "osnet", "tracking", "light") if name in root},
            "siglip2": siglip, "cameras": cameras, "dormant_cameras": dormant_cameras,
            "camera_order": camera_order, "slot_profiles": slot_profiles,
            "disabled_file": str(disabled_file)}
