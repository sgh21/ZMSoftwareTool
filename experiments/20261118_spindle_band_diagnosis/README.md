# 主轴频带诊断合成验证

频带目录来自 2026-10-30 的实验汇总。导出脚本重读三类完整归档波形，使用统一的 30 个频带特征。同通道健康峰值的上四分位数用作仿真模板的幅值底限，抑制极低幅值使比例放大的现象。每类保留一档波形用于生成测试信号。

```powershell
$spindlePython = 'D:\Softwares\miniconda3\envs\ZMSoftware\python.exe'
$spindleArchive = 'D:/WorkSpace/ZMProject/DataGeneration/ExperimentResults'
& $spindlePython -B experiments/20261118_spindle_band_diagnosis/build_catalog.py $spindleArchive
& $spindlePython -B experiments/20261118_spindle_band_diagnosis/validate_synthetic.py $spindleArchive data/reports/spindle_band_diagnosis_20261118/repro
```

验证从真实 Qt 入口导入 42 次独立合成健康采集并建立基线，另用 21 次合成采集校准四类概率。测试包括 15 次合成正常采集、三类各 3 档幅值变化、整体幅值翻倍，以及正常和三类故障的实时原始加速度回放。各档 dB 是注入谱形的最大变化量。输出目录包含软件截图、判定与概率明细、可导入 ZIP 和可回放记录。验收范围为合成数据上的软件行为。
