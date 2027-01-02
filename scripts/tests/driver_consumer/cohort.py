"""Package Driver and its versioned, publishable workspace dependency closure."""
import json
import subprocess


def members():
    doc = json.loads(subprocess.check_output([
        "cargo", "metadata", "--no-deps", "--locked", "--format-version", "1"
    ]))
    packages = {p["name"]: p for p in doc["packages"]}
    selected = {}
    pending = ["kwavers-driver"]
    while pending:
        name = pending.pop()
        if name in selected:
            continue
        package = packages[name]
        if package["publish"] == []:
            raise ValueError(f"{name} is not publishable")
        selected[name] = package["version"]
        for dependency in package["dependencies"]:
            if "path" in dependency and not (
                dependency["kind"] == "dev" and dependency["req"] == "*"
            ):
                pending.append(dependency["name"])
    return selected


if __name__ == "__main__":
    packages = members()
    subprocess.run(["cargo", "package", "--locked",
                    *(arg for name in sorted(packages) for arg in ("-p", name))], check=True)
