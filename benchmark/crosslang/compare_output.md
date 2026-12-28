| case | model | class | against | compared | worst at | discrepancy | rule | |
|---|---|---|---|---|---|---|---|---|
| columbus | GWR-bisquare-adaptive | gwr_b | R | 147 | k2_i16 | 5.3e-14 | 1e-05 | ok |
| columbus | GWR-bisquare-adaptive | gwr_fit | R | 1 | AICc | 2.7e-15 | 1e-05 | ok |
| columbus | GWR-bisquare-adaptive | gwr_se | R | 147 | k1_i25 | 3.4e-02 | 1e-05 | **FAIL** GWmodel: another sigma2 |
| columbus | GWR-gaussian-fixed | gwr_b | R | 147 | k2_i19 | 3.5e-14 | 1e-08 | ok |
| columbus | GWR-gaussian-fixed | gwr_fit | R | 1 | AICc | 5.9e-16 | 1e-08 | ok |
| columbus | GWR-gaussian-fixed | gwr_se | R | 147 | k2_i38 | 1.5e-02 | 1e-08 | **FAIL** GWmodel: another sigma2 |
| columbus | LM | stat | R | 4 | robust_error | 7.8e-14 | 1e-08 | ok |
| columbus | Moran | stat | R | 4 | Var | 1.0e-15 | 1e-08 | ok |
| columbus | SAC | est | R | 5 | rho | 7.3e-06 | 1e-03 | ok |
| columbus | SAC | loglik | R | 1 | loglik | 3.3e-11 | 1e-04 | ok |
| columbus | SAC | s2 | R | 1 | s2 | 1.6e-07 | 1e-04 | ok |
| columbus | SAC | se | R | 5 | rho | 2.1e-06 | 1e-03 | ok |
| columbus | SAR | effects | R | 6 | indirect_x2 | 6.4e-11 | 1e-04 | ok |
| columbus | SAR | est | R | 4 | rho | 1.4e-10 | 1e-03 | ok |
| columbus | SAR | loglik | R | 1 | loglik | 0.0e+00 | 1e-04 | ok |
| columbus | SAR | s2 | R | 1 | s2 | 3.8e-12 | 1e-04 | ok |
| columbus | SAR | se | R | 4 | rho | 1.3e-11 | 1e-03 | ok |
| columbus | SDEM | est | R | 6 | lambda | 5.0e-07 | 1e-03 | ok |
| columbus | SDEM | loglik | R | 1 | loglik | 0.0e+00 | 1e-04 | ok |
| columbus | SDEM | s2 | R | 1 | s2 | 1.8e-08 | 1e-04 | ok |
| columbus | SDEM | se | R | 6 | const | 8.5e-08 | 1e-03 | ok |
| columbus | SDM | effects | R | 6 | total_x2 | 9.1e-09 | 1e-04 | ok |
| columbus | SDM | est | R | 6 | rho | 6.7e-08 | 1e-03 | ok |
| columbus | SDM | loglik | R | 1 | loglik | 0.0e+00 | 1e-04 | ok |
| columbus | SDM | s2 | R | 1 | s2 | 2.4e-09 | 1e-04 | ok |
| columbus | SDM | se | R | 6 | rho | 1.0e-08 | 1e-03 | ok |
| columbus | SEM | est | R | 4 | lambda | 2.3e-07 | 1e-03 | ok |
| columbus | SEM | loglik | R | 1 | loglik | 0.0e+00 | 1e-04 | ok |
| columbus | SEM | s2 | R | 1 | s2 | 1.1e-08 | 1e-04 | ok |
| columbus | SEM | se | R | 4 | lambda | 4.5e-08 | 1e-03 | ok |
| columbus | SEM-GMM | gmm_est | R | 4 | const | 5.0e-01 | 1e-02 | **FAIL** sphet: another second step |
| columbus | SEM-GMM | gmm_se | R | 4 | lambda | 2.3e-01 | 1e-02 | **FAIL** sphet: another second step |
| columbus | SLX | stat | R | 10 | se_W_x1 | 4.2e-15 | 1e-08 | ok |
| columbus | GWR-bisquare-adaptive | gwr_b | PySAL | 147 | k2_i19 | 2.3e-07 | 1e-05 | ok |
| columbus | GWR-bisquare-adaptive | gwr_fit | PySAL | 3 | trS | 1.2e-07 | 1e-05 | ok |
| columbus | GWR-bisquare-adaptive | gwr_se | PySAL | 147 | k3_i35 | 3.2e-07 | 1e-05 | ok |
| columbus | GWR-gaussian-fixed | gwr_b | PySAL | 147 | k3_i9 | 2.3e-14 | 1e-08 | ok |
| columbus | GWR-gaussian-fixed | gwr_fit | PySAL | 3 | sigma2 | 2.6e-15 | 1e-08 | ok |
| columbus | GWR-gaussian-fixed | gwr_se | PySAL | 147 | k2_i47 | 6.6e-15 | 1e-08 | ok |
| columbus | LM | stat | PySAL | 4 | robust_error | 6.0e-14 | 1e-08 | ok |
| columbus | SAR | est | PySAL | 4 | rho | 5.4e-08 | 1e-03 | ok |
| columbus | SAR | loglik | PySAL | 1 | loglik | 0.0e+00 | 1e-04 | ok |
| columbus | SAR | s2 | PySAL | 1 | s2 | 1.5e-09 | 1e-04 | ok |
| columbus | SAR | se | PySAL | 4 | rho | 5.1e-09 | 1e-03 | ok |
| columbus | SDEM | est | PySAL | 6 | lambda | 1.7e-07 | 1e-03 | ok |
| columbus | SDEM | loglik | PySAL | 1 | loglik | 6.8e-13 | 1e-04 | ok |
| columbus | SDEM | s2 | PySAL | 1 | s2 | 6.1e-09 | 1e-04 | ok |
| columbus | SDEM | se | PySAL | 6 | const | 2.9e-08 | 1e-03 | ok |
| columbus | SDM | est | PySAL | 6 | rho | 1.7e-07 | 1e-03 | ok |
| columbus | SDM | loglik | PySAL | 1 | loglik | 0.0e+00 | 1e-04 | ok |
| columbus | SDM | s2 | PySAL | 1 | s2 | 6.1e-09 | 1e-04 | ok |
| columbus | SDM | se | PySAL | 6 | rho | 2.7e-08 | 1e-03 | ok |
| columbus | SEM | est | PySAL | 4 | lambda | 1.5e-07 | 1e-03 | ok |
| columbus | SEM | loglik | PySAL | 1 | loglik | 1.1e-13 | 1e-04 | ok |
| columbus | SEM | s2 | PySAL | 1 | s2 | 7.4e-09 | 1e-04 | ok |
| columbus | SEM | se | PySAL | 4 | lambda | 3.0e-08 | 1e-03 | ok |
| columbus | SEM-GMM | gmm_est | PySAL | 4 | lambda | 1.9e-06 | 1e-02 | ok |
| columbus | SEM-GMM | gmm_se | PySAL | 4 | x2 | 2.5e-01 | 1e-02 | **FAIL** HC3 against the plain sandwich (beta) |
| columbus | SLX | stat | PySAL | 10 | x1 | 1.3e-14 | 1e-08 | ok |
| municipalities | LM | stat | R | 4 | robust_lag | 1.5e-12 | 1e-08 | ok |
| municipalities | Moran | stat | R | 4 | Var | 8.5e-15 | 1e-08 | ok |
| municipalities | SAC | est | R | 5 | lambda | 1.3e-05 | 1e-03 | ok |
| municipalities | SAC | loglik | R | 1 | loglik | 7.2e-11 | 1e-04 | ok |
| municipalities | SAC | s2 | R | 1 | s2 | 6.6e-07 | 1e-04 | ok |
| municipalities | SAC | se | R | 5 | lambda | 2.8e-06 | 1e-03 | ok |
| municipalities | SAR | effects | R | 6 | indirect_x2 | 5.3e-08 | 1e-04 | ok |
| municipalities | SAR | est | R | 4 | rho | 2.3e-07 | 1e-03 | ok |
| municipalities | SAR | loglik | R | 1 | loglik | 2.3e-13 | 1e-04 | ok |
| municipalities | SAR | s2 | R | 1 | s2 | 2.7e-09 | 1e-04 | ok |
| municipalities | SAR | se | R | 4 | rho | 1.2e-08 | 1e-03 | ok |
| municipalities | SDEM | est | R | 6 | lambda | 5.1e-07 | 1e-03 | ok |
| municipalities | SDEM | loglik | R | 1 | loglik | 1.1e-11 | 1e-04 | ok |
| municipalities | SDEM | s2 | R | 1 | s2 | 1.0e-08 | 1e-04 | ok |
| municipalities | SDEM | se | R | 6 | const | 4.7e-08 | 1e-03 | ok |
| municipalities | SDM | effects | R | 6 | indirect_x2 | 7.2e-08 | 1e-04 | ok |
| municipalities | SDM | est | R | 6 | rho | 3.6e-07 | 1e-03 | ok |
| municipalities | SDM | loglik | R | 1 | loglik | 4.5e-13 | 1e-04 | ok |
| municipalities | SDM | s2 | R | 1 | s2 | 6.8e-09 | 1e-04 | ok |
| municipalities | SDM | se | R | 6 | rho | 2.9e-08 | 1e-03 | ok |
| municipalities | SEM | est | R | 4 | lambda | 4.2e-07 | 1e-03 | ok |
| municipalities | SEM | loglik | R | 1 | loglik | 0.0e+00 | 1e-04 | ok |
| municipalities | SEM | s2 | R | 1 | s2 | 8.7e-09 | 1e-04 | ok |
| municipalities | SEM | se | R | 4 | lambda | 3.8e-08 | 1e-03 | ok |
| municipalities | SEM-GMM | gmm_est | R | 4 | x1 | 5.1e-01 | 1e-02 | **FAIL** sphet: another second step |
| municipalities | SEM-GMM | gmm_se | R | 4 | lambda | 1.2e-01 | 1e-02 | **FAIL** sphet: another second step |
| municipalities | SLX | stat | R | 10 | x2 | 1.6e-14 | 1e-08 | ok |
| municipalities | LM | stat | PySAL | 4 | robust_lag | 6.6e-12 | 1e-08 | ok |
| municipalities | SAR | est | PySAL | 4 | rho | 1.7e-07 | 1e-03 | ok |
| municipalities | SAR | loglik | PySAL | 1 | loglik | 2.3e-13 | 1e-04 | ok |
| municipalities | SAR | s2 | PySAL | 1 | s2 | 2.0e-09 | 1e-04 | ok |
| municipalities | SAR | se | PySAL | 4 | rho | 9.2e-09 | 1e-03 | ok |
| municipalities | SDEM | est | PySAL | 6 | lambda | 2.2e-06 | 1e-03 | ok |
| municipalities | SDEM | loglik | PySAL | 1 | loglik | 1.5e-11 | 1e-04 | ok |
| municipalities | SDEM | s2 | PySAL | 1 | s2 | 4.2e-08 | 1e-04 | ok |
| municipalities | SDEM | se | PySAL | 6 | const | 2.0e-07 | 1e-03 | ok |
| municipalities | SDM | est | PySAL | 6 | rho | 8.5e-07 | 1e-03 | ok |
| municipalities | SDM | loglik | PySAL | 1 | loglik | 2.3e-13 | 1e-04 | ok |
| municipalities | SDM | s2 | PySAL | 1 | s2 | 1.6e-08 | 1e-04 | ok |
| municipalities | SDM | se | PySAL | 6 | rho | 6.9e-08 | 1e-03 | ok |
| municipalities | SEM | est | PySAL | 4 | lambda | 1.8e-06 | 1e-03 | ok |
| municipalities | SEM | loglik | PySAL | 1 | loglik | 2.3e-13 | 1e-04 | ok |
| municipalities | SEM | s2 | PySAL | 1 | s2 | 3.7e-08 | 1e-04 | ok |
| municipalities | SEM | se | PySAL | 4 | lambda | 1.6e-07 | 1e-03 | ok |
| municipalities | SEM-GMM | gmm_est | PySAL | 4 | x1 | 5.0e-07 | 1e-02 | ok |
| municipalities | SEM-GMM | gmm_se | PySAL | 4 | x2 | 3.0e-02 | 1e-02 | **FAIL** HC3 against the plain sandwich (beta) |
| municipalities | SLX | stat | PySAL | 10 | x2 | 1.3e-13 | 1e-08 | ok |
| parishes | LM | stat | R | 4 | robust_lag | 5.3e-10 | 1e-08 | ok |
| parishes | Moran | stat | R | 4 | Var | 7.4e-14 | 1e-08 | ok |
| parishes | SAR | est | R | 5 | const | 2.4e-06 | 1e-03 | ok |
| parishes | SAR | loglik | R | 1 | loglik | 7.7e-12 | 1e-04 | ok |
| parishes | SAR | s2 | R | 1 | s2 | 1.4e-08 | 1e-04 | ok |
| parishes | SAR | se | R | 5 | rho | 1.4e-03 | 2e-02 | ok |
| parishes | SDM | est | R | 8 | rho | 1.4e-06 | 1e-03 | ok |
| parishes | SDM | loglik | R | 1 | loglik | 0.0e+00 | 1e-04 | ok |
| parishes | SDM | s2 | R | 1 | s2 | 1.0e-08 | 1e-04 | ok |
| parishes | SDM | se | R | 8 | rho | 2.0e-03 | 2e-02 | ok |
| parishes | SEM | est | R | 5 | lambda | 2.4e-05 | 1e-03 | ok |
| parishes | SEM | loglik | R | 1 | loglik | 9.6e-09 | 1e-04 | ok |
| parishes | SEM | s2 | R | 1 | s2 | 1.8e-07 | 1e-04 | ok |
| parishes | SEM | se | R | 5 | lambda | 2.0e-03 | 2e-02 | ok |
| parishes | SEM-GMM | gmm_est | R | 5 | const | 1.6e+00 | 1e-02 | **FAIL** sphet: another second step |
| parishes | SEM-GMM | gmm_se | R | 5 | x1 | 2.3e-01 | 1e-02 | **FAIL** sphet: another second step |
| parishes | SLX | stat | R | 14 | x2 | 1.8e-13 | 1e-08 | ok |
| parishes | LM | stat | PySAL | 4 | robust_lag | 7.5e-09 | 1e-08 | ok |
| parishes | SAR | est | PySAL | 5 | const | 1.9e-06 | 1e-03 | ok |
| parishes | SAR | loglik | PySAL | 1 | loglik | 2.7e-12 | 1e-04 | ok |
| parishes | SAR | s2 | PySAL | 1 | s2 | 1.1e-08 | 1e-04 | ok |
| parishes | SAR | se | PySAL | 5 | rho | 1.4e-03 | 2e-02 | ok |
| parishes | SDEM | est | PySAL | 8 | lambda | 8.0e-08 | 1e-03 | ok |
| parishes | SDEM | loglik | PySAL | 1 | loglik | 0.0e+00 | 1e-04 | ok |
| parishes | SDEM | s2 | PySAL | 1 | s2 | 5.9e-10 | 1e-04 | ok |
| parishes | SDEM | se | PySAL | 8 | lambda | 2.0e-03 | 2e-02 | ok |
| parishes | SDM | est | PySAL | 8 | rho | 2.4e-06 | 1e-03 | ok |
| parishes | SDM | loglik | PySAL | 1 | loglik | 9.1e-13 | 1e-04 | ok |
| parishes | SDM | s2 | PySAL | 1 | s2 | 1.8e-08 | 1e-04 | ok |
| parishes | SDM | se | PySAL | 8 | rho | 2.0e-03 | 2e-02 | ok |
| parishes | SEM | est | PySAL | 5 | lambda | 7.8e-07 | 1e-03 | ok |
| parishes | SEM | loglik | PySAL | 1 | loglik | 1.8e-12 | 1e-04 | ok |
| parishes | SEM | s2 | PySAL | 1 | s2 | 5.8e-09 | 1e-04 | ok |
| parishes | SEM | se | PySAL | 5 | lambda | 2.0e-03 | 2e-02 | ok |
| parishes | SEM-GMM | gmm_est | PySAL | 5 | lambda | 5.9e-04 | 1e-02 | ok |
| parishes | SEM-GMM | gmm_se | PySAL | 5 | const | 8.6e-03 | 1e-02 | ok |
| parishes | SLX | stat | PySAL | 14 | W_x2 | 5.6e-11 | 1e-08 | ok |
| panel | PSAR-LY-twoway | est | R | 3 | rho | 7.0e-08 | 1e-03 | ok |
| panel | PSAR-LY-twoway | loglik | R | 1 | loglik | 1.1e-13 | 1e-04 | ok |
| panel | PSAR-LY-twoway | s2 | R | 1 | s2 | 3.9e-10 | 1e-04 | ok |
| panel | PSAR-LY-twoway | se | R | 3 | rho | 2.0e-09 | 1e-03 | ok |
| panel | PSAR-LY-unit | est | R | 3 | rho | 1.9e-07 | 1e-03 | ok |
| panel | PSAR-LY-unit | loglik | R | 1 | loglik | 4.5e-13 | 1e-04 | ok |
| panel | PSAR-LY-unit | s2 | R | 1 | s2 | 2.4e-09 | 1e-04 | ok |
| panel | PSAR-LY-unit | se | R | 3 | rho | 1.4e-08 | 1e-03 | ok |
| panel | PSDM-LY-twoway | est | R | 5 | rho | 1.7e-07 | 1e-03 | ok |
| panel | PSDM-LY-twoway | loglik | R | 1 | loglik | 1.1e-13 | 1e-04 | ok |
| panel | PSDM-LY-twoway | s2 | R | 1 | s2 | 8.1e-10 | 1e-04 | ok |
| panel | PSDM-LY-twoway | se | R | 5 | rho | 4.5e-09 | 1e-03 | ok |
| panel | PSDM-LY-unit | est | R | 5 | rho | 6.6e-08 | 1e-03 | ok |
| panel | PSDM-LY-unit | loglik | R | 1 | loglik | 4.7e-12 | 1e-04 | ok |
| panel | PSDM-LY-unit | s2 | R | 1 | s2 | 8.2e-10 | 1e-04 | ok |
| panel | PSDM-LY-unit | se | R | 5 | rho | 4.4e-09 | 1e-03 | ok |
| panel | PSEM-LY-twoway | est | R | 3 | lambda | 3.7e-07 | 1e-03 | ok |
| panel | PSEM-LY-twoway | loglik | R | 1 | loglik | 2.3e-13 | 1e-04 | ok |
| panel | PSEM-LY-twoway | s2 | R | 1 | s2 | 2.1e-09 | 1e-04 | ok |
| panel | PSEM-LY-twoway | se | R | 3 | lambda | 1.1e-08 | 1e-03 | ok |
| panel | PSEM-LY-unit | est | R | 3 | lambda | 1.1e-06 | 1e-03 | ok |
| panel | PSEM-LY-unit | loglik | R | 1 | loglik | 1.1e-13 | 1e-04 | ok |
| panel | PSEM-LY-unit | s2 | R | 1 | s2 | 1.3e-08 | 1e-04 | ok |
| panel | PSEM-LY-unit | se | R | 3 | lambda | 8.2e-08 | 1e-03 | ok |
| panel | PSAR-direct | est | PySAL | 3 | rho | 9.7e-07 | 1e-03 | ok |
| panel | PSAR-direct | loglik | PySAL | 1 | loglik | 5.0e+03 | 1e-04 | **FAIL** spreg omits a constant |
| panel | PSAR-direct | s2 | PySAL | 1 | s2 | 1.1e-08 | 1e-04 | ok |
| panel | PSAR-direct | se | PySAL | 3 | rho | 1.2e-01 | 1e-03 | **FAIL** T against T - 1 periods in the trace terms |
| panel | PSDM-direct | est | PySAL | 5 | rho | 8.1e-07 | 1e-03 | ok |
| panel | PSDM-direct | loglik | PySAL | 1 | loglik | 5.0e+03 | 1e-04 | **FAIL** spreg omits a constant |
| panel | PSDM-direct | s2 | PySAL | 1 | s2 | 9.1e-09 | 1e-04 | ok |
| panel | PSDM-direct | se | PySAL | 5 | rho | 1.1e-01 | 1e-03 | **FAIL** T against T - 1 periods in the trace terms |
| panel | PSEM-direct | est | PySAL | 3 | lambda | 7.3e-08 | 1e-03 | ok |
| panel | PSEM-direct | s2 | PySAL | 1 | s2 | 8.4e-10 | 1e-04 | ok |
| panel | PSEM-direct | se | PySAL | 3 | lambda | 5.1e-09 | 1e-03 | ok |
| gravity | NB-both | glm_est | R | 2 | x1 | 1.4e-07 | 1e-05 | ok |
| gravity | NB-both | glm_fit | R | 3 | alpha | 7.8e-10 | 1e-05 | ok |
| gravity | NB-both | glm_se | R | 2 | x1 | 2.1e-08 | 1e-05 | ok |
| gravity | NB-dest | glm_est | R | 2 | x1 | 2.5e-07 | 1e-05 | ok |
| gravity | NB-dest | glm_fit | R | 3 | alpha | 4.5e-09 | 1e-05 | ok |
| gravity | NB-dest | glm_se | R | 2 | x1 | 3.9e-08 | 1e-05 | ok |
| gravity | NB-origin | glm_est | R | 2 | x1 | 2.0e-07 | 1e-05 | ok |
| gravity | NB-origin | glm_fit | R | 3 | alpha | 2.3e-11 | 1e-05 | ok |
| gravity | NB-origin | glm_se | R | 2 | x1 | 6.0e-08 | 1e-05 | ok |
| gravity | PPML-both | glm_est | R | 2 | x1 | 1.4e-14 | 1e-05 | ok |
| gravity | PPML-both | glm_fit | R | 2 | loglik | 7.2e-15 | 1e-05 | ok |
| gravity | PPML-both | glm_se | R | 2 | x1 | 2.4e-09 | 1e-05 | ok |
| gravity | PPML-dest | glm_est | R | 2 | x2 | 7.0e-15 | 1e-05 | ok |
| gravity | PPML-dest | glm_fit | R | 2 | loglik | 5.0e-15 | 1e-05 | ok |
| gravity | PPML-dest | glm_se | R | 2 | x1 | 2.5e-11 | 1e-05 | ok |
| gravity | PPML-origin | glm_est | R | 2 | x1 | 3.0e-14 | 1e-05 | ok |
| gravity | PPML-origin | glm_fit | R | 2 | loglik | 4.5e-15 | 1e-05 | ok |
| gravity | PPML-origin | glm_se | R | 2 | x2 | 7.9e-10 | 1e-05 | ok |
| iv400 | SARAR-het-pkg | pkg_est | R | 5 | rho | 2.9e-01 | 5e-01 | ok |
| iv400 | SARAR-het-pkg | pkg_se | R | 5 | w1 | 1.9e-02 | 2e-01 | ok |
| iv400 | SARAR-hom-pkg | pkg_est | R | 5 | rho | 2.9e-01 | 5e-01 | ok |
| iv400 | SARAR-hom-pkg | pkg_se | R | 5 | lambda | 5.8e-02 | 2e-01 | ok |
| iv400 | SARAR-het-parts | iv_est | PySAL | 5 | lambda | 2.6e-08 | 1e-04 | ok |
| iv400 | SARAR-het-parts | iv_se | PySAL | 5 | lambda | 3.7e-10 | 1e-04 | ok |
| iv400 | SARAR-het-parts | iv_stat | PySAL | 2 | overid | 5.7e-10 | 1e-04 | ok |
| iv400 | SARAR-het-pkg | pkg_est | PySAL | 5 | rho | 2.8e-01 | 5e-01 | ok |
| iv400 | SARAR-het-pkg | pkg_se | PySAL | 5 | lambda | 1.0e-02 | 2e-01 | ok |
| iv400 | SARAR-hom-parts | iv_est | PySAL | 5 | lambda | 1.7e-06 | 1e-04 | ok |
| iv400 | SARAR-hom-parts | iv_se | PySAL | 5 | const | 7.7e-08 | 1e-04 | ok |
| iv400 | SARAR-hom-parts | iv_stat | PySAL | 2 | overid | 2.1e-07 | 1e-04 | ok |
| iv400 | SARAR-hom-pkg | pkg_est | PySAL | 5 | rho | 2.8e-01 | 5e-01 | ok |
| iv400 | SARAR-hom-pkg | pkg_se | PySAL | 4 | rho | 5.3e-02 | 2e-01 | ok |
| dynpanel | DSAR-twoway-parts | qml_est | R | 5 | rho | 6.3e-07 | 1e-02 | ok |
| dynpanel | DSAR-twoway-parts | qml_se | R | 5 | rho | 1.1e-08 | 1e-02 | ok |
| dynpanel | DSAR-twoway-pkg | pkg_est | R | 5 | y_lag | 7.7e-01 | 5e-01 | **FAIL** SDPDmod: rho off its optimum, infinite sum |
| dynpanel | DSAR-twoway-pkg | pkg_se | R | 5 | rho | 6.8e-02 | 2e-01 | ok |
| dynpanel | DSAR-twoway-pkg | qml_raw | R | 5 | rho | 3.9e-01 | 5e-02 | **FAIL** SDPDmod: rho off its optimum, infinite sum |
| dynpanel | DSAR-unit-parts | qml_est | R | 5 | rho | 6.2e-07 | 1e-02 | ok |
| dynpanel | DSAR-unit-parts | qml_se | R | 5 | rho | 1.5e-08 | 1e-02 | ok |
| dynpanel | DSAR-unit-pkg | pkg_est | R | 5 | y_lag | 6.8e-01 | 5e-01 | **FAIL** SDPDmod: rho off its optimum, infinite sum |
| dynpanel | DSAR-unit-pkg | pkg_se | R | 5 | rho | 6.7e-02 | 2e-01 | ok |
| dynpanel | DSAR-unit-pkg | qml_raw | R | 5 | rho | 2.7e-01 | 5e-02 | **FAIL** SDPDmod: rho off its optimum, infinite sum |
| dynpanel | GMM-diff | dyn_est | R | 3 | x1 | 1.5e-14 | 1e-06 | ok |
| dynpanel | GMM-diff | dyn_se | R | 3 | x2 | 9.2e-16 | 1e-06 | ok |
| dynpanel | GMM-diff | dyn_stat | R | 13 | one_x2 | 6.2e-16 | 1e-06 | ok |
| dynpanel | GMM-diff-collapsed | dyn_est | R | 3 | x1 | 5.6e-15 | 1e-06 | ok |
| dynpanel | GMM-diff-collapsed | dyn_se | R | 3 | x2 | 1.9e-16 | 1e-06 | ok |
| dynpanel | GMM-diff-collapsed | dyn_stat | R | 13 | J | 4.3e-15 | 1e-06 | ok |
| dynpanel | GMM-sys | dyn_est | R | 3 | x1 | 1.8e-14 | 1e-06 | ok |
| dynpanel | GMM-sys | dyn_se | R | 3 | x2 | 7.4e-16 | 1e-06 | ok |
| dynpanel | GMM-sys | dyn_stat | R | 13 | J | 3.1e-15 | 1e-06 | ok |
| dynpanel | GMM-sys-collapsed | dyn_est | R | 3 | x1 | 1.2e-14 | 1e-06 | ok |
| dynpanel | GMM-sys-collapsed | dyn_se | R | 3 | y_lag | 8.7e-16 | 1e-06 | ok |
| dynpanel | GMM-sys-collapsed | dyn_stat | R | 13 | J | 1.0e-14 | 1e-06 | ok |

214 of 232 rules hold; 0 of the failures unexplained.

| case | N | model | Julia (s) | Julia, first call (s) | R (s) | PySAL (s) |
|---|---|---|---|---|---|---|
| lattice900 | 900 | SAR | 0.082 | 0.94 | 2.110 | 0.296 |
| lattice900 | 900 | SDM | 0.084 | 0.25 | 2.080 | 0.277 |
| lattice900 | 900 | SEM | 0.039 | 0.81 | 1.390 | 0.225 |
| lattice900 | 900 | GWR | 0.026 | 0.06 | 0.090 | 0.162 |
| parishes | 2882 | SAR | 0.273 | 1.18 | 6.700 | 3.043 |
| parishes | 2882 | SDM | 0.242 | 0.45 | 6.720 | 3.569 |
| parishes | 2882 | SEM | 0.221 | 1.06 | 7.060 | 3.418 |
| parishes | 2882 | GWR | 0.107 | 0.13 | 1.730 | 0.329 |
| lattice6400 | 6400 | SAR | 0.477 | 1.44 | 2.970 | 22.246 |
| lattice6400 | 6400 | SDM | 0.429 | 0.68 | 2.950 | 22.392 |
| lattice6400 | 6400 | SEM | 0.422 | 1.25 | 3.170 | 21.654 |
| lattice6400 | 6400 | GWR | 0.199 | 0.23 | 7.030 | 0.879 |
