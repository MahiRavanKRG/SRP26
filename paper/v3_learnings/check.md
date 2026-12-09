pass

# check.md - independent recomputation of the paper's trained-grid numbers

Source: 1696 run JSONs and their `.wmse.npy` files under `results/v2/bigmama/final`. Script: `paper/v3_learnings/check_numbers.py` (own DM test and Holm; reads no CSV, no make_tables).

Per-window loss means vs JSON MSE: largest relative difference 1.4e-09 (ok).
Winner cells that are exact ties between identical models (the win is credited to the name that sorts first, in both scripts): ETTh1 H=192: cyclenet_fixed, cyclenet_pro_linear, cyclenet_pro_linear_ci; ETTh1 H=336: cyclenet_fixed, cyclenet_pro_linear, cyclenet_pro_linear_ci.
Macros checked: 115 of 319 in `tables/numbers.tex`. Not covered here: foundation, fine-tuning, stride-1, DSOF, decomposition, band-share, cross-machine and DM-size macros.

| macro | numbers.tex | recomputed | |
|---|---|---|---|
| `cmpCycCNNCIvsCycCNN` | -0.29 | -0.29 | ok |
| `cmpCycCNNCIvsCycCNNdmA` | 2 | 2 | ok |
| `cmpCycCNNCIvsCycCNNdmB` | 3 | 3 | ok |
| `cmpCycCNNCIvsCycCNNwins` | 17/28 | 17/28 | ok |
| `cmpCycCNNCIvsCycLinCI` | +15.13 | +15.13 | ok |
| `cmpCycCNNCIvsCycLinCIdmA` | 0 | 0 | ok |
| `cmpCycCNNCIvsCycLinCIdmB` | 22 | 22 | ok |
| `cmpCycCNNCIvsCycLinCIwins` | 1/32 | 1/32 | ok |
| `cmpCycFixedvsLinear` | -2.27 | -2.27 | ok |
| `cmpCycFixedvsLineardmA` | 10 | 10 | ok |
| `cmpCycFixedvsLineardmB` | 2 | 2 | ok |
| `cmpCycFixedvsLinearwins` | 27/32 | 27/32 | ok |
| `cmpCycLinCIvsCycLin` | -1.94 | -1.94 | ok |
| `cmpCycLinCIvsCycLindmA` | 8 | 8 | ok |
| `cmpCycLinCIvsCycLindmB` | 3 | 3 | ok |
| `cmpCycLinCIvsCycLinwins` | 17/28 | 17/28 | ok |
| `cmpCycLinCIvsLinear` | -1.75 | -1.75 | ok |
| `cmpCycLinCIvsLineardmA` | 6 | 6 | ok |
| `cmpCycLinCIvsLineardmB` | 2 | 2 | ok |
| `cmpCycLinCIvsLinearwins` | 26/32 | 26/32 | ok |
| `cmpCycMLPCIvsCycLinCI` | -1.94 | -1.94 | ok |
| `cmpCycMLPCIvsCycLinCIdmA` | 9 | 9 | ok |
| `cmpCycMLPCIvsCycLinCIdmB` | 1 | 1 | ok |
| `cmpCycMLPCIvsCycLinCIwins` | 20/32 | 20/32 | ok |
| `cmpCycMLPCIvsCycMLP` | -1.64 | -1.64 | ok |
| `cmpCycMLPCIvsCycMLPdmA` | 5 | 5 | ok |
| `cmpCycMLPCIvsCycMLPdmB` | 0 | 0 | ok |
| `cmpCycMLPCIvsCycMLPwins` | 25/28 | 25/28 | ok |
| `cmpCycSORCIvsCycLinCI` | +0.52 | +0.52 | ok |
| `cmpCycSORCIvsCycLinCIdmA` | 6 | 6 | ok |
| `cmpCycSORCIvsCycLinCIdmB` | 4 | 4 | ok |
| `cmpCycSORCIvsCycLinCIwins` | 14/32 | 14/32 | ok |
| `cmpCycSORCIvsCycSOR` | -1.99 | -1.99 | ok |
| `cmpCycSORCIvsCycSORdmA` | 7 | 7 | ok |
| `cmpCycSORCIvsCycSORdmB` | 0 | 0 | ok |
| `cmpCycSORCIvsCycSORwins` | 20/28 | 20/28 | ok |
| `cmpDCTLinvsLinear` | -0.33 | -0.33 | ok |
| `cmpDCTLinvsLineardmA` | 13 | 13 | ok |
| `cmpDCTLinvsLineardmB` | 3 | 3 | ok |
| `cmpDCTLinvsLinearwins` | 24/32 | 24/32 | ok |
| `cmpDLinearvsLinear` | -0.12 | -0.12 | ok |
| `cmpDLinearvsLineardmA` | 7 | 7 | ok |
| `cmpDLinearvsLineardmB` | 5 | 5 | ok |
| `cmpDLinearvsLinearwins` | 23/32 | 23/32 | ok |
| `cmpHaarLinvsLinear` | -0.16 | -0.16 | ok |
| `cmpHaarLinvsLineardmA` | 11 | 11 | ok |
| `cmpHaarLinvsLineardmB` | 2 | 2 | ok |
| `cmpHaarLinvsLinearwins` | 25/32 | 25/32 | ok |
| `cmpPatchTSTvsCycFixed` | -0.55 | -0.55 | ok |
| `cmpPatchTSTvsCycFixeddmA` | 5 | 5 | ok |
| `cmpPatchTSTvsCycFixeddmB` | 1 | 1 | ok |
| `cmpPatchTSTvsCycFixedwins` | 20/32 | 20/32 | ok |
| `cmpPatchTSTvsCycMLPCI` | -0.92 | -0.92 | ok |
| `cmpPatchTSTvsCycMLPCIdmA` | 2 | 2 | ok |
| `cmpPatchTSTvsCycMLPCIdmB` | 0 | 0 | ok |
| `cmpPatchTSTvsCycMLPCIwins` | 20/32 | 20/32 | ok |
| `cmpSTFTLinvsLinear` | +1.95 | +1.95 | ok |
| `cmpSTFTLinvsLineardmA` | 0 | 0 | ok |
| `cmpSTFTLinvsLineardmB` | 22 | 22 | ok |
| `cmpSTFTLinvsLinearwins` | 4/32 | 4/32 | ok |
| `cmprFFTLinvsLinear` | -0.30 | -0.30 | ok |
| `cmprFFTLinvsLineardmA` | 12 | 12 | ok |
| `cmprFFTLinvsLineardmB` | 3 | 3 | ok |
| `cmprFFTLinvsLinearwins` | 25/32 | 25/32 | ok |
| `cycLinEtthTwoSevenTwenty` | 0.4298 | 0.4298 | ok |
| `dlinearEtthTwoSevenTwenty` | 0.3931 | 0.3931 | ok |
| `dmCycBetterCells` | ETTm2, Solar, Traffic, Weather | ETTm2, Solar, Traffic, Weather | ok |
| `dmCycWorseCells` | ETTh2 $H{=}336$, ETTh2 $H{=}720$ | ETTh2 $H{=}336$, ETTh2 $H{=}720$ | ok |
| `dmElecCells` | 4 | 4 | ok |
| `dmElecFixedBetter` | 4 | 4 | ok |
| `dmTieMax` | 17 | 17 | ok |
| `dmTieMed` | 10 | 10 | ok |
| `dmTieOne` | 2 | 2 | ok |
| `dmWinnerCells` | ETTh1 $H{=}720$ (rFFT-Lin), Electricity $H{=}192$ (Cyc-Fixed), Electricity $H{=}336$ (Cyc-Fixed), Solar $H{=}192$ (PatchTST) | ETTh1 $H{=}720$ (rFFT-Lin), Electricity $H{=}192$ (Cyc-Fixed), Electricity $H{=}336$ (Cyc-Fixed), Solar $H{=}192$ (PatchTST) | ok |
| `dmWinnerSig` | 4 | 4 | ok |
| `elecCycFixed` | 0.1582 | 0.1582 | ok |
| `elecCycLinCI` | 0.1690 | 0.1690 | ok |
| `linFamSpreadBigData` | 1.1 | 1.1 | ok |
| `linFamSpreadMed` | 1.0 | 1.0 | ok |
| `medGapFifth` | 2.7 | 2.7 | ok |
| `medGapSecond` | 0.6 | 0.6 | ok |
| `medSeedCV` | 0.44 | 0.44 | ok |
| `medWithinThree` | 5.5 | 5.5 | ok |
| `nCells` | 32 | 32 | ok |
| `nDMBartlett` | 22 | 22 | ok |
| `nDMIdentical` | 18 | 18 | ok |
| `nDMTests` | 1040 | 1040 | ok |
| `nDistinctWinners` | 6 | 6 | ok |
| `nModels` | 19 | 19 | ok |
| `nRuns` | 1696 | 1696 | ok |
| `nSeedCells` | 544 | 544 | ok |
| `nTrained` | 17 | 17 | ok |
| `nTrainedRuns` | 1632 | 1632 | ok |
| `nUnstable` | 18 | 18 | ok |
| `rankCycCNNCI` | 15.9 | 15.9 | ok |
| `rankCycFixed` | 5.2 | 5.2 | ok |
| `rankCycLinCI` | 5.9 | 5.9 | ok |
| `rankCycMLPCI` | 5.3 | 5.3 | ok |
| `rankDLinear` | 8.9 | 8.9 | ok |
| `rankLinear` | 9.8 | 9.8 | ok |
| `rankPatchTST` | 3.9 | 3.9 | ok |
| `rankSTFTLin` | 13.0 | 13.0 | ok |
| `rankrFFTLin` | 7.1 | 7.1 | ok |
| `rfftEtthTwoSevenTwenty` | 0.3911 | 0.3911 | ok |
| `singleSeedFlipMax` | 9 | 9 | ok |
| `singleSeedFlipMin` | 4 | 4 | ok |
| `trafficSevenTwentyCycLin` | 0.6986 | 0.6986 | ok |
| `trafficSevenTwentyCycLinStd` | 0.2013 | 0.2013 | ok |
| `winsCycFixed` | 8 | 8 | ok |
| `winsCycLinCI` | 2 | 2 | ok |
| `winsCycMLPCI` | 6 | 6 | ok |
| `winsDCT` | 3 | 3 | ok |
| `winsPatchTST` | 11 | 11 | ok |
| `winsTF` | 5 | 5 | ok |
| `winsrFFT` | 2 | 2 | ok |
