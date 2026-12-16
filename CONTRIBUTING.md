# Contributing

## Reproduce a failure

Share the exact command, Python and package versions, OS, selected Warp profile, expected behavior and smallest model you can distribute. For simulation issues include the case ID, pose, applied effort, timestep and measured response. Review paths and asset names in reports before posting. Keep proprietary files local.

## Run the core checks

```sh
uv sync --locked --python 3.12
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q -m "unit or smoke"
uv build
```

Use the same dependency lock for the optional runtime.

```sh
uv run --locked --extra warp pytest -q -m "unit or smoke"
uv run --locked --extra warp mjcf-doctor smoke examples/rotor.xml --cases S5 --warp-steps 10
```

## External robot regressions

The core suite runs without downloaded robot models. To exercise larger models with Git installed, review the [manifest](benchmarks/manifest.json) and the upstream model licenses first.

```sh
uv run --locked python benchmarks/fetch.py --list
uv run --locked python benchmarks/fetch.py --all
uv run --locked pytest -q -m benchmark
```

Use `--only so101_urdf` to fetch just one entry. The fetcher checks out pinned revisions, verifies entry file SHA-256 hashes and leaves unrelated checkouts alone. Move a mismatched checkout aside before fetching. The benchmark suite discovers the models present locally. Check that seven cases ran for a full benchmark pass.

The external models come from [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and [Unitree ROS](https://github.com/unitreerobotics/unitree_ros). Their files are excluded from the source archive and Python packages. Do not include downloaded assets or generated derivatives in a contribution.

## Review checklist

- Write a minimal regression test. Assert the physical property affected and the behavior without opt-in.
- Exercise an exported model after moving its folder. Check that a failed export produces no candidate reference.
- Keep CLI, Python, MCP and the JSON schema consistent. Update the changelog for changed defaults.
- For a release, build a source distribution and wheel, install the wheel into an empty environment, check both command entry points and replay the two examples in the README.
