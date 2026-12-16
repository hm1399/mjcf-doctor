# Changelog

## 0.3.0 · Preview

### Migration from 0.2

- Start with `inspect` or `smoke`. The experimental `fix` command requires explicit approval for changes to physics and topology. Enable collision mesh splitting with `--convex-decomp`. See the [approval table](README.md#review-an-experimental-repair).
- The report schema is 1.1. Check `summary.status`, `verification`, actual case results and `outputs.fixed_xml`. An unavailable standalone S5 or required Warp check exits 3. An unavailable optional S5 contributes zero passes.
- A blocked export has no candidate path. Only reviewed changes that reach a reloaded file count as fixed. A candidate can still fail a simulation.
- Strict inspections count unresolved rule warnings. Zero damping and armature are informational when valid.

### New checks

- Compare compiled properties, observed contacts and matched short trajectories with `compare`, `compare_models` or `mjcf_compare`.
- Preserve URDF joint limits before import. Check serialized candidates against the compiled model, bundle local file assets and report the real XML diff.
- Preserve inferred body inertia during eligible CoACD splits. Restrict optional collision exclusions to observed overlaps between eligible bodies.
- Check the full simulated duration, include accelerations during contact, and report unavailable joint sweeps. Distinguish static Warp rules, real CPU loads and requested simulation steps.
- Provide locked core and Warp environments, a bundled rotor example, pinned optional benchmarks and the MCP playbook in the wheel.
