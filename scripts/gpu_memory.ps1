# Only sample the specific inference process created by this benchmark.
param([Parameter(Mandatory)][int]$ServerId)
$ErrorActionPreference = 'Stop'
$proc = Get-Process -Id $ServerId
if ($proc.ProcessName -ne 'llama-server') { throw 'Expected the local inference service.' }
$prefix = "\GPU Process Memory(pid_$($ServerId)_*)\"
$labels = 'Shared Usage', 'Dedicated Usage', 'Total Committed'
$counters = foreach ($label in $labels) { $prefix + $label }
Get-Counter -Counter $counters -Continuous -SampleInterval 1 | ForEach-Object {
    if ($proc.HasExited) { exit 0 }
    $all = $_.CounterSamples
    $values = foreach ($label in $labels) {
        $total = 0L
        $count = 0
        foreach ($entry in $all) {
            if ($entry.Path.EndsWith('\'+$label,[StringComparison]::OrdinalIgnoreCase)) {
                if ($entry.Status -gt 1 -or $entry.CookedValue -lt 0) { throw "Invalid $label sample" }
                $total += [long]$entry.CookedValue
                $count++
            }
        }
        if ($count -eq 0 -or $count * 3 -ne $all.Count) { throw "Missing $label counter" }
        $total
    }
    [Console]::WriteLine($values -join ' ')
}
