param([int]$Port=8000)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    uv sync --frozen --dev
    if ($LASTEXITCODE) { throw 'Python dependency install failed.' }
    npm.cmd --prefix web ci --ignore-scripts --no-fund --no-audit
    if ($LASTEXITCODE) { throw 'Client dependency install failed.' }
    npm.cmd --prefix web run build
    if ($LASTEXITCODE) { throw 'Client build failed.' }
    uv run --no-sync link-sieve verify
    if ($LASTEXITCODE) { throw 'Evidence verification failed.' }
    uv run --no-sync link-sieve serve --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}
