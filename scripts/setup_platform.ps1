param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Version = & $Python --version
if ($Version -notmatch "Python 3\.14\.") {
    throw "Activate the project's Python 3.14 environment first. Current interpreter: $Version"
}

$Packages = @(
    @{ Path = "Data Engineering"; Extra = "dev" },
    @{ Path = "Numerical Computing Lab"; Extra = "app,dev" },
    @{ Path = "NLP"; Extra = "dev,embeddings" },
    @{ Path = "Knowledge base"; Extra = "semantic" },
    @{ Path = "RAG"; Extra = "dev,ui,ollama" },
    @{ Path = "Machine Learning"; Extra = "dev" },
    @{ Path = "Computer Vision"; Extra = "dev" },
    @{ Path = "LLM"; Extra = "dev" },
    @{ Path = "Agentic AI"; Extra = "dev" },
    @{ Path = "PoC-Vertex AI"; Extra = "dev" }
)

foreach ($Package in $Packages) {
    Push-Location (Join-Path $Root $Package.Path)
    try {
        Write-Host "Installing $($Package.Path)..."
        $Requirement = ".[$($Package.Extra)]"
        & $Python -m pip install -e $Requirement
        if ($LASTEXITCODE -ne 0) { throw "Could not install $($Package.Path)." }
    }
    finally {
        Pop-Location
    }
}

Write-Host "All platform modules are installed. Start the interface with: python -m streamlit run app.py"
