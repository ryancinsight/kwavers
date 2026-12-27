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
    data = get(result, :p, nothing)
    if isnothing(data)
        data = result[:p_max]
    end
    @assert all(isfinite, data) && maximum(abs, data) > 0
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
                  steps=m.kgrid.Nt[], history=haskey(result, :p))
        write(joinpath(output, name * ".json"), JSON.json(meta))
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
