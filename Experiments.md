# 5 Experiments

In this section, we first evaluate the proposed method on the public XJTU lithium-ion battery dataset to verify its effectiveness. We then further assess its performance on a real-world bearing dataset collected from a steel-plant width-sizing machine in Tangshan, China (hereafter referred to as the Tangsteel dataset). All experiments were conducted using MATLAB 2019a and Python 3.7 on a workstation equipped with an Intel i5-8400 CPU and an NVIDIA RTX 2080 Ti GPU.

## 5.1 Lithium-Ion Battery SOH Estimation

### 5.1.1 Dataset Description

The XJTU lithium-ion battery dataset [32] was used in this experiment. The dataset contains 55 batteries operated under six charging and discharging strategies. Each battery was cycled to the end of life, defined as the point at which its capacity decreased below 80% of the initial capacity.

To simulate few-shot settings, one experimental task was constructed by considering both battery-level differences and operating-condition variations. The detailed settings are presented in Table 1.

**Table 1. Experimental settings on the XJTU lithium-ion battery dataset**

| Domain               | Split    | Battery      | Charge-Discharge Cycles | Charge/Discharge Rate |
| -------------------- | -------- | ------------ | ----------------------- | --------------------- |
| Source domain (XJTU) | Training | 2C_battery-1 | 390                     | 2/1                   |
| Source domain (XJTU) | Training | 3C_battery-2 | 292                     | 3/1                   |
| Target domain (XJTU) | Testing  | 3C_battery-1 | 299                     | 3/1                   |

### 5.1.2 Experimental Evaluation

As shown in Fig. 5, after adopting BiTIDE together with domain-adversarial transfer learning, the source and target domain features overlap substantially along the dominant degradation trajectory, which verifies that degradation knowledge can be effectively transferred.

![](Experiments_files/fig5_feature_distribution.png)

*Fig. 5. Feature distributions of the source and target domains before and after adaptation*

![](Experiments_files/fig6_tsne.png)

*Fig. 6. t-SNE visualization of feature enhancement for lithium-ion batteries*

Fig. 6 shows t-SNE visualizations of deep features before and after training. Before training, samples from different degradation stages heavily overlap; after training, they separate clearly along the RUL direction, indicating improved lifetime evolution representation.

Fig. 7 presents probability density curves for three frequency bands. Mid- and high-frequency features exhibit greater source–target overlap, consistent with the Wasserstein distances, confirming that frequency importance effectively reflects cross-domain transfer contribution differences.

![](Experiments_files/fig7_pdf_bands.png)

*Fig. 7. One-dimensional projected probability density distributions of different frequency bands*

#### (3) Comparison Experiments

To evaluate the effectiveness of BiTIDE, we compare it with eight representative methods for lithium-ion Battery SOH Estimation. The detailed information is provided in Table 3.

**Table 3. Eight representative methods**

| Method name              | Method type                         | RMSE          | Implementation                                                   |
| ------------------------ | ----------------------------------- | ------------- | ---------------------------------------------------------------- |
| FFT-band + PatchTST-like | No transfer learning                | 0.1291±0.0512 | FFT band decomposition with patch Transformer                    |
| Ensemble baseline        | No transfer learning                | 0.0858±0.0494 | Ensemble of Hybrid LSTM-Transformer                              |
| PatchFormer              | No transfer learning                | 0.0865±0.0279 | Patch-based Transformer                                          |
| Fine-tuning TL           | Transfer learning with deep model   | 0.0821±0.0099 | CNN-LSTM-Attention with source pretraining and target finetuning |
| DANN                     | Transfer learning with deep model   | 0.1124±0.0118 | CNN-LSTM-Attention with GRL-based domain adversarial learning    |
| DAT                      | Transfer learning with deep model   | 0.0764±0.0106 | Domain-Adaptive Transformer                                      |
| Meta-learning            | Few-shot adaptation with deep model | 0.126±0.0264  | Reptile-style meta-learning with GRU encoder                     |
| RUL-QMoE                 | Advanced deep model                 | 0.0912±0.0073 | Mixture-of-Experts with quantile regression                      |
| Our method               | BiTIDE                              | 0.0432±0.0054 | Bidirectional interaction                                        |

![](Experiments_files/fig8_task1_results.png)

*Fig. 8. Results of eight representative methods on Task 1*

Fig. 8 presents the prediction results, together with the RMSE and MAE distributions. BiTIDE achieves the lowest average error under both metrics, demonstrating higher prediction accuracy and robustness.

## 5.2 Validation in the Tangsteel

### 5.2.1 Dataset Description

To further evaluate the proposed method under real-world industrial conditions, we use the TangSteel dataset, collected from the main bearing of a sizing press at Tangshan Iron and Steel Co., Ltd., together with the public IEEE PHM 2012 dataset as the source domain. The PHM dataset contains full-life measurements of 17 bearings acquired on the PRONOSTIA platform under three operating conditions (1800, 1650, and 1500 rpm with loads of 4000, 4200, and 5000 N, respectively) at 25.6 kHz, with one sample recorded every 10 s. As illustrated in Fig. 9, Bearings B1_1, B1_3, and B1_4 under condition 1 are used as the source-domain data, retaining 100 samples after the early-fault stage and all samples from the rapid degradation stage. For the TangSteel bearing, samples from the 2857th to the 2957th sampling point, corresponding to the 100 samples immediately preceding the rapid degradation stage, are used as the target-domain training set. Samples from the 2957th to the 4283rd sampling point, covering the period from the beginning of rapid degradation to complete failure, are used as the target-domain test set.

<table width="100%">
<tr>
<td width="40%"><img src="Experiments_files/fig10a_sizing_machine.jpeg" width="100%"></td>
<td width="50%"><img src="Experiments_files/fig10b_fault_records.png" width="100%"></td>
</tr>
</table>

*Fig. 10. Introduction of a classical width-sizing machine, where (a) schematic diagram and (b) visual fault records of the Tangsteel dataset*

#### Experimental Settings

To illustrate the degradation process, Fig. 11 presents the root mean square (RMS) values of the measured vibration signals. The RMS curve reflects the transition of the bearing from the healthy stage to the early degradation stage and then to the rapid degradation stage.

<table width="100%">
<tr>
<td width="35%" valign="top"><img src="Experiments_files/fig11_degradation_a.png" width="430"></td>
<td width="60%" valign="top"><img src="Experiments_files/fig11_degradation_b.png" width="430"></td>
</tr>
</table>

*Fig. 11. Acceleration vibration signal and degradation process of the Tangsteel data*

Fig. 12 shows the RUL prediction results on the TangSteel dataset. Relative RUL values are used as prediction labels, where relative RUL (normalized to [1, 0]) is converted to hours using offline degradation durations. This conversion directly reflects the remaining time before equipment failure. Despite the strong noise and complex operating conditions, BiTIDE closely follows the overall degradation trend.

To evaluate the necessity of bidirectional interaction in BiTIDE, we remove the Feedback and Enhancement operations separately, as shown in Fig. 13. Both variants exhibit larger fluctuations and prediction errors, whereas the complete model produces smoother predictions that better match the ground truth, confirming the importance of both operations.

| Variant         | RMSE            | MAE             |
|:---------------:|:---------------:|:---------------:|
| Full BiTIDE     | 0.0737±0.0235   | 0.0663±0.0354   |
| w/o Enhancement | 0.1429 ± 0.0381 | 0.1192 ± 0.0387 |
| w/o Feedback    | 0.1175 ± 0.0397 | 0.0922 ± 0.0094 |

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><img src="Experiments_files/fig12_rul_prediction.png" width="400"><br><i>Fig. 12. RUL prediction results on the TangSteel dataset</i></td>
<td width="50%" align="center" valign="top"><img src="Experiments_files/fig13_ablation.png" width="450"><br><i>Fig. 13. Prediction results of the ablation experiments</i></td>
</tr>
</table>

#### Comparison Experiments

We compare BiTIDE with six representative RUL prediction methods. Their detailed information is summarized in Table 4.

**Table 4. Seven classic RUL prediction methods**

| Method name                    | Method type                       | RMSE          | Implementation                                                          |
|:------------------------------:|:---------------------------------:|:-------------:|:-----------------------------------------------------------------------:|
| Cheng’s method[16]             | Transfer learning with deep model | 0.5860±0.0019 | LSTM with CNN and MMD features                                          |
| Da Costa’s method[17]          | Transfer learning with deep model | 0.4073±0.0023 | LSTM_DANN                                                               |
| Zhang’s method[19]             | Transfer learning with deep model | 0.3359±0.0076 | Weighted time embedding transformer                                     |
| CWT-CNN[47]                    | Time-frequency deep model         | 0.2808±0.0045 | Continuous wavelet transform combined with convolutional neural network |
| WTFormer[48]                   | Time-frequency deep model         | 0.2932±0.0069 | Wavelet transform-based Transformer                                     |
| Time-Frequency Transformer[49] | Time-frequency deep model         | 0.2414±0.0058 | Time-frequency representation combined with Transformer encoder         |
| BiTIDE (our method)            | ——                                | 0.0722±0.0235 | Bidirectional interaction                                               |

![](Experiments_files/fig13_comparison.png)

*Fig. 13. Comparison results*

Fig. 13 shows that BiTIDE clearly outperforms all compared methods. Specifically, Collected from lab and industrial environments respectively, the PHM and TangSteel datasets exhibit marked differences. Under these conditions, the large fluctuations and systematic biases in some comparison methods therefore stem mainly from the substantial cross-domain gap and the lack of late-stage degradation data in the target domain, rather than from inconsistent experimental settings.
