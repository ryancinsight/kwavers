# Run each unedited KWave.jl numerical example in its own module. The three
# visualization front ends require a display or notebook and have no solver gate.
using KWave
using JSON

function run_example(path, output)
    name = splitext(basename(path))[1]
    m = Module()
    Base.include(m, path)
    # Julia 1.12 tracks the world age of globals defined by include.
    Base.invokelatest(check_example, m, name, output)
end

function check_example(m, name, output)
    if name == "diff_bioheat_1d"
        @assert all(isfinite, m.T_history) && maximum(m.T_final) > m.T0
        write(joinpath(output, "temperature"), m.T_history[m.x_center, :])
        return
    end
    result = name == "pr_time_reversal_2d" ? m.result_fwd : m.result
    data = result[haskey(result, :p) ? :p : :p_max]
    @assert all(isfinite, data) && maximum(abs, data) > 0
    if name in ("ivp_1d_simulation", "ivp_homogeneous_medium_2d", "ivp_3d_simulation",
                "pr_fft_reconstruction_2d", "pr_time_reversal_2d", "us_beamforming_2d")
        # Export the actual initial condition after the solver's default smoothing.
        p0 = smooth(m.source.p0; restore_max=true)
        write(joinpath(output, name * ".p0"), Float64.(p0))
        write(joinpath(output, name * ".sensor"), UInt8.(m.sensor_mask))
        write(joinpath(output, name * ".pressure"), Float64.(data))
        factor = ndims(p0) == 3 ? 4 : 32
        meta = (; refinement=factor, shape=size(p0), dx=m.dx, speed=1500.0, dt=m.kgrid.dt[],
                  steps=m.kgrid.Nt[], history=haskey(result, :p))
        write(joinpath(output, name * ".json"), JSON.json(meta))
        grid = deepcopy(m.kgrid)
        grid.Nt[] = factor * meta.steps
        grid.dt[] = meta.dt / factor
        refined = kspace_first_order(grid, m.medium, m.source, m.sensor)
        # Julia starts u at +dt/2. Its first velocity update reaches
        # +3dt/2, so pressure following that update is at +2dt.
        # Sample at t = original_dt, 2*original_dt, ..., (Nt-1)*original_dt.
        measured = meta.history ? refined[:p][:, factor-1:factor:end-factor] : refined[:p_max]
        write(joinpath(output, name * ".fine_pressure"), Float64.(measured))
    end
    if name in ("us_phased_array_3d", "tvsp_homogeneous_medium_2d")
        # The original scripts repeat the same drive on each active point.
        src = m.source
        @assert all(row -> row == src.p[1, :], eachrow(src.p))
        for (field, values) in (("drive", src.p[1, :]), ("pressure", data))
            write(joinpath(output, name * "." * field), Float64.(values))
        end
        for (field, values) in (("source", src.p_mask), ("sensor", m.sensor_mask))
            write(joinpath(output, name * "." * field), UInt8.(values))
        end
        meta = (; shape=size(src.p_mask), dx=m.dx, speed=m.c0, dt=m.kgrid.dt[],
                  steps=m.kgrid.Nt[], refinement=8, history=haskey(result, :p))
        write(joinpath(output, name * ".json"), JSON.json(meta))

        # Preserve the physical duration and rate of pressure injection.
        # Interpolate the original sampled increments on the finer grid.
        factor = meta.refinement
        trace = src.p[1, :]
        nt = factor * meta.steps
        fine = zeros(nt)
        for t in 0:nt-1
            i, r = divrem(t, factor)
            fine[t+1] = ((factor-r)*trace[i+1] + r*get(trace, i+2, 0.0)) / factor^2
        end
        grid = deepcopy(m.kgrid)
        grid.Nt[] = nt
        grid.dt[] = meta.dt / factor
        drive = KWaveSource(p_mask=src.p_mask, p=repeat(fine', count(src.p_mask), 1))
        refined = kspace_first_order(grid, m.medium, drive, m.sensor)
        write(joinpath(output, name * ".fine_drive"), fine)
        write(joinpath(output, name * ".fine_pressure"),
              Float64.(refined[meta.history ? :p : :p_max]))
    end
end

paths = filter(p -> endswith(p, ".jl") && !startswith(basename(p), "vis_"),
               readdir(joinpath(dirname(Base.active_project()), "examples"); join=true))
@assert length(paths) == 14
failed = String[]
for path in paths
    try
        seconds = @elapsed run_example(path, ARGS[1])
        println("Upstream ", basename(path), " passed in ", round(seconds; digits=3), " s")
    catch ex
        showerror(stderr, ex, catch_backtrace())
        push!(failed, basename(path))
    end
end
isempty(failed) || error("Failed upstream Julia examples: ", failed)
