using CropSystems
using Documenter

DocMeta.setdocmeta!(CropSystems, :DocTestSetup, :(using CropSystems); recursive=true)

makedocs(;
    modules=[CropSystems],
    authors="Mandar Chandorkar",
    sitename="CropSystems.jl",
    checkdocs=:exports,
    format=Documenter.HTML(;
        canonical="https://mandar2812.github.io/CropSystems.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
        "Crop & Soil Systems" => "models.md",
        "Simulation & Data API" => "api.md",
        "Interactive Pluto Notebook" => "notebook.md",
    ],
)

deploydocs(;
    repo="github.com/mandar2812/CropSystems.jl",
    devbranch="main",
)
