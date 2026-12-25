# Rebuilds the synthetic audio and pictures (Windows: the Huihui zh-CN voice and Microsoft YaHei).
# Run from the repository root:  powershell -ExecutionPolicy Bypass -File testdata/make_media.ps1
Add-Type -AssemblyName System.Speech, System.Drawing
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$speech = @{
 'zh_10s' = '大家好，现在开始今天的项目评审会。首先请各模块负责人依次汇报本周的进展，然后我们讨论风险和下一步计划。'
 'zh_20s' = '大家好，现在开始今天的项目评审会。本周接口联调已经完成，性能基线测试也跑过了一轮。目前主要的问题是内存占用偏高，另外有三个用例偶尔失败。测试组正在定位原因，预计周三之前给出结论，周五完成修复并重新验证。'
 'zh_30s' = '大家好，现在开始今天的项目评审会。本周接口联调已经完成，性能基线测试也跑过了一轮。目前主要的问题是内存占用偏高，另外有三个用例偶尔失败。测试组正在定位原因，预计周三之前给出结论，周五完成修复并重新验证。下周的重点是优化方案评审和异常处理补充。请各位负责人在本周五下班前更新进度表和风险清单，并上传到共享目录，逾期的议题顺延到下一次会议。'
}
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($name in $speech.Keys) {
  $target = [double]($name -replace '\D', '')
  # pick the speaking rate whose length is closest to the name, never past Whisper's 30 s window
  $best = $null
  foreach ($rate in -4..4) {
    $path = Join-Path $root "asr\$name.tmp"
    $voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $voice.SelectVoice('Microsoft Huihui Desktop'); $voice.Rate = $rate
    $voice.SetOutputToWaveFile($path, $format); $voice.Speak($speech[$name]); $voice.Dispose()
    $seconds = ((Get-Item $path).Length - 46) / 32000
    if ($seconds -le 29.8 -and ($null -eq $best -or [math]::Abs($seconds - $target) -lt [math]::Abs($best - $target))) {
      $best = $seconds; Move-Item -Force $path (Join-Path $root "asr\$name.wav")
    } else { Remove-Item $path }
  }
  Set-Content -Encoding UTF8 (Join-Path $root "asr\$name.txt") $speech[$name]
  "$name $([math]::Round($best, 2)) s"
}
function Draw($path, $width, $height, $size, $lines, $step) {
  $bitmap = New-Object System.Drawing.Bitmap($width, $height)
  $g = [System.Drawing.Graphics]::FromImage($bitmap)
  $g.Clear([System.Drawing.Color]::White); $g.TextRenderingHint = 'AntiAlias'
  $font = New-Object System.Drawing.Font('Microsoft YaHei', $size, [System.Drawing.FontStyle]::Regular, [System.Drawing.GraphicsUnit]::Pixel)
  $y = [int](($height - $step * $lines.Count) / 2)
  foreach ($line in $lines) { $g.DrawString($line, $font, [System.Drawing.Brushes]::Black, 12, $y); $y += $step }
  $bitmap.Save($path, [System.Drawing.Imaging.ImageFormat]::Png); $g.Dispose(); $bitmap.Dispose()
}
Draw (Join-Path $root 'det\notice_page.png') 736 960 30 @('项目评审会议通知', '时间：2030 年 4 月 8 日 10:00', '地点：三号会议室', '参加人员：项目经理、各模块负责人', '一、汇报本周进度', '二、讨论风险与应对措施', '三、确认下一阶段计划', '请于 4 月 5 日前提交材料', '联系人：项目办公室') 70
Draw (Join-Path $root 'rec\line_zh.png') 320 48 24 @('项目评审会议 10:00') 34
Draw (Join-Path $root 'rec\line_mixed.png') 320 48 22 @('Build v2.6 已通过 128/128') 32
# A coloured scene for the picture-text match model
$bitmap = New-Object System.Drawing.Bitmap(224, 224)
$g = [System.Drawing.Graphics]::FromImage($bitmap); $g.SmoothingMode = 'AntiAlias'
$g.Clear([System.Drawing.Color]::FromArgb(240, 240, 240))
$g.FillRectangle((New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(200, 90, 60))), 30, 40, 160, 140)
$g.FillEllipse((New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(60, 180, 40))), 72, 70, 80, 80)
$bitmap.Save((Join-Path $root 'match\shapes.png'), [System.Drawing.Imaging.ImageFormat]::Png); $g.Dispose(); $bitmap.Dispose()
