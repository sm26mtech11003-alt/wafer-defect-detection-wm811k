# Joins the parts back into wm811k-wafer-map.zip and checks the SHA-256 (Windows PowerShell).
#   powershell -ExecutionPolicy Bypass -File join_parts.ps1
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$info = Get-Content (Join-Path $here 'checksums.json') -Raw | ConvertFrom-Json
$out = Join-Path $here $info.original_file
$fs = [System.IO.File]::Create($out)
foreach ($p in $info.parts) {
    $bytes = [System.IO.File]::ReadAllBytes((Join-Path $here $p.file))
    $fs.Write($bytes, 0, $bytes.Length)
}
$fs.Close()
$hash = (Get-FileHash $out -Algorithm SHA256).Hash.ToLower()
if ($hash -eq $info.sha256) { Write-Output "OK: $($info.original_file) sha256 matches" } else { Write-Output "Checksum mismatch: $hash" }
