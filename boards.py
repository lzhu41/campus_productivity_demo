"""The models listed on the orchestrator page and the named combinations of them.

One file per platform, shared by every viewer, because the running models are shared too.
Changing the list never starts or stops a service."""
import json
import threading

from ingest import InputError

_lock = threading.Lock()
FIELDS = dict(add={"id"}, remove={"id"}, load={"name"}, save={"name", "ids"},
              rename={"name", "to"}, delete={"name"})
MAX_IDS, MAX_COMBOS = 100, 30
# what a platform lists before anyone has changed it: INT8 speech on the CPU, embedding on the iGPU
DEFAULT = ("ov_whisper:CPU", "UHD770/OVMS/embedding")


def _ident(value):
    if not isinstance(value, str) or not 0 < len(value) <= 200:
        raise InputError("无效模型 / Invalid model")
    return value


def _name(value):
    value = value.strip() if isinstance(value, str) else ""
    if not 0 < len(value) <= 30:
        raise InputError("组合名称需为 1–30 个字 / Name needs 1–30 characters")
    return value


def read(path):
    try:
        state = json.loads(path.read_text("utf8"))
        return dict(list=list(state["list"]), active=state["active"], combos=list(state["combos"]))
    except FileNotFoundError:
        # as every platform set up before has it, so a new one looks the same
        return dict(list=list(DEFAULT), active="默认", combos=[dict(name="默认", ids=list(DEFAULT))])
    except (OSError, ValueError, KeyError, TypeError):
        return dict(list=[], active=None, combos=[])


def change(path, data):
    action = data.get("action")
    if not isinstance(action, str) or action not in FIELDS or set(data) != FIELDS[action] | {"action"}:
        raise InputError("无效组合操作 / Invalid combination request")
    with _lock:
        state = read(path)
        combos = {c["name"]: c for c in state["combos"]}

        def found(name):
            if name not in combos:
                raise InputError("组合不存在 / No such combination")
            return combos[name]

        if action == "add":
            ident = _ident(data["id"])
            if ident not in state["list"]:
                state["list"].append(ident)
        elif action == "remove":
            state["list"] = [i for i in state["list"] if i != _ident(data["id"])]
        elif action == "load":
            combo = found(_name(data["name"]))
            state["list"], state["active"] = list(combo["ids"]), combo["name"]
        elif action == "save":
            name, ids = _name(data["name"]), data["ids"]
            if not isinstance(ids, list) or not 0 < len(ids) <= MAX_IDS:
                raise InputError("设备框中没有模型或模型过多 / The list is empty or too long")
            ids = list(dict.fromkeys(_ident(i) for i in ids))
            if name not in combos and len(combos) >= MAX_COMBOS:
                raise InputError("组合数量已满 / Too many combinations")
            combos[name] = dict(name=name, ids=ids)
            state["list"], state["active"] = list(ids), name
        elif action == "rename":
            old, new = _name(data["name"]), _name(data["to"])
            found(old)
            if new != old and new in combos:
                raise InputError("已有同名组合 / That name is taken")
            combos = {new if k == old else k: dict(v, name=new) if k == old else v for k, v in combos.items()}
            if state["active"] == old:
                state["active"] = new
        else:
            name = _name(data["name"])
            found(name)
            del combos[name]
            if state["active"] == name:
                state["active"] = None
        if len(state["list"]) > MAX_IDS:
            raise InputError("设备框中的模型过多 / The list is too long")
        state["combos"] = list(combos.values())
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".tmp")
        part.write_text(json.dumps(state, ensure_ascii=False), "utf8")
        part.replace(path)
        return state
