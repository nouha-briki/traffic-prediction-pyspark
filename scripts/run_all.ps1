$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:JAVA_HOME = 'C:\Program Files\Eclipse Adoptium\jdk-11.0.33.10001-hotspot'
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
$env:HADOOP_HOME = Join-Path $root 'tools\hadoop'
$env:Path = "$env:HADOOP_HOME\bin;$env:Path"
$env:PYSPARK_PYTHON = Join-Path $root '.venv311\Scripts\python.exe'
$env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON
& .\.venv311\Scripts\python.exe -m src.run_pipeline
& .\.venv311\Scripts\python.exe -m src.streaming_app --once
