# Provenire · What can a studio tell us that a scan cannot?
# 3D 扫描之外，工作室能补充什么信息？

[Follow-up · Do training-only labels help? / 只在训练时提供标注有用吗？](TRANSFER.md)

A groove appears on a ceramic relief. An XYZ scan records its shape. A studio archivist can check the same location in an earlier photograph. Only the artist or other reliable documentation could explain why the groove was left there. These are separate claims.

陶瓷浮雕上有一道凹痕。点云记录它的形状。工作室档案员能核对早期照片的对应位置。至于为什么留下这道痕迹，还需要艺术家说明或其他可靠记录。三类信息应分开保存。

![Two simulated surface patches / 两块模拟浮雕](relief/patches.svg)

[Sample annotation / 标注样例](relief/annotation.json) · [Straight / 直线](relief/straight.ply) · [Wavy / 波浪形](relief/wavy.ply) · [Pre-run plan / 实验前假设](https://github.com/michaelyuqia/transformer/blob/18b84ad5db5fa0c4158c957697a7a2f80590aa59/provenire/PLAN.md)

## 1. Question and prediction / 问题与假设

Can a correctly linked observation help distinguish an intentional groove from a later mark? We expected lower loss than with mislinked records because geometry alone cannot separate identical surfaces with different histories. We also expected most of the advantage to vanish when the observation was withheld. We did not know when the model would begin trusting the record over geometry.

同一处凹痕可能有不同来历。我们预计，正确关联的历史照片记录能降低预测误差。判断时拿走这条记录，优势应该大部分消失。真正未知的是，当形状和档案冲突时，模型会在训练的哪个阶段开始更多地采用档案信息？

## 2. Design / 实验设计

All data are simulated. We generated 32 XYZ patches from two paths, four depths and four angles. A geometry extractor converts 1,681 points per patch into **path, depth and orientation** tokens. The Task A Transformer reads these tokens and a note, without seeing raw images or raw XYZ coordinates.

全部数据均为模拟。我们生成了 32 个三维表面局部，每个有 1,681 个点。程序先测出**走向、深度、角度**，再把它们和一条记录交给 Task A 的 Transformer。模型不直接读取原始点云或照片。

Each patch has 16 alternative histories. The simulated rule makes 12 of 16 straight grooves intentional and 12 of 16 wavy grooves later marks. The photo observation agrees with the origin in 14 of 16 cases. These are assumptions we programmed. Real photographs can miss existing marks, and a mark present in the studio can still be accidental.

每个局部对应 16 种假想历史。我们设定直线凹痕中 12 个是有意设计，波浪形凹痕中 12 个是后来出现的。旧照记录在 16 次中有 14 次与设定的来源一致。这些比例是实验条件。现实中，旧照可能漏掉细节，作品在工作室时也可能已有意外划痕。

We trained on 24 patches (384 histories) and held out 8 patches (128 histories) with new depth–angle combinations. Ten matched seeds, four conditions, 400 SGD updates each, one attention head, width 32, learning rate 0.15. Each batch used the same 16 histories twice, once with the assigned note and once without. We measured origin predictions every 25 steps. The **primary comparison** permutes the observation within each identical scan, preserving its counts and removing its association with the individual history.

训练集有 24 个局部、384 种历史，评估集有 8 个局部、128 种历史，深度与角度的组合在训练中没有出现过。四组各用相同的 10 个随机种子，每次训练 400 步。每批 16 种历史各出现两次，一次带指定记录，一次隐藏记录。每 25 步评估一次。**主对照**只在同一份点云的不同历史之间重排记录，保持记录总数和比例不变。

## 3. Results / 结果

| Evidence at prediction / 判断时的信息 | Early accuracy / 早期 | Step 400 / 第400步 | Final loss / 最终损失 | Record hidden / 隐藏记录 |
|---|---:|---:|---:|---:|
| Geometry alone / 仅几何 | 59.9% | 75.0% | 0.5890 | 75.0% |
| Repeat shape / 重复描述形状 | 63.6% | 75.0% | 0.5866 | 74.4% |
| Mislinked photo / 旧照记录错配 | 61.0% | 75.0% | 0.5874 | 75.0% |
| Linked photo / 旧照记录正确关联 | 69.3% | **86.4%** | **0.3767** | 71.3% |

Early accuracy averages six checkpoints from steps 25 to 150. The linked-minus-mislinked final loss difference averaged −0.2107 nats (paired SD 0.0140), lower in all ten seeds. Seeds measure initialization and sampling variation on one synthetic dataset. They do not represent different studios.

早期准确率是第 25 至 150 步六个检查点的平均值。最终正确关联组比错配组平均少 0.2107 的损失，10 个种子方向一致。它们只代表同一模拟数据下的不同初始化与抽样，不能当作 10 家工作室。

## 4. What surprised us / 反常结果与排查

When the two signals conflicted, the model followed the photo 45% of the time at step 125, 85% at step 300, 100% at step 375 and 91.25% at step 400. The progression was uneven. Accuracy reached 87.5% at step 375 and fell to 86.4% by step 400. We retained the planned endpoint.

当两类信息冲突时，模型跟随旧照记录的比例在第 125 步是 45%，第 300 步是 85%，第 375 步达到 100%，第 400 步回落到 91.25%。学习过程有波动。第 375 步准确率达到 87.5%，最终下降到 86.4%。报告保留预先约定的第 400 步结果。

- **Measurement / 指标** — Restricting predictions to the two origin labels left the final accuracies unchanged. 只允许模型在两种来源中选择，最终准确率不变。
- **Design / 设计** — Counting identical inputs gives a 75% ceiling for geometry alone and 87.5% with the linked observation. Simply following the photo already achieves 87.5%. The model did not beat that rule. 按相同输入统计，几何组上限为 75%，正确关联组上限为 87.5%。直接照照片记录来判断就有 87.5%，模型没有超过这个简单规则。
- **Counterfactual / 反事实** — Keeping the same geometry and swapping only visible versus absent changed the two-class answer in 91.25% of patch–seed pairs. This confirms reliance on the note. 固定几何，只切换旧照可见与未见，91.25% 的局部与种子组合发生改判。这说明模型确实使用了记录。
- **Failure / 局限** — Hiding the note after training reduced accuracy to 71.25%, below the scan-only baseline. The model did not consistently fall back to the geometry shortcut. We have not established why. 隐藏记录后，准确率降到 71.25%，低于纯几何组。模型没有稳定地退回到依赖形状的策略，原因仍待验证。

## 5. Follow-up on missing records / 缺失记录的追查

After seeing the drop, we [specified a replay test](ORDER_PLAN.md). At step 375 we froze each seed’s scan and linked models. Replaying the original last 25 batches matched all 20 endpoints on hidden loss, hidden accuracy and ordinary accuracy. Seeds 0 and 3 accounted for the entire original accuracy deficit. We then changed only the order of those intact batches, using ten matched permutations per seed and averaging within each seed first.

| Final batch order | Scan accuracy | Linked, record hidden | Hidden accuracy gap | Hidden loss gap (nats) | Linked, record present |
|---|---:|---:|---:|---:|---:|
| Original | 75.00% | 71.25% | −3.75 pp | +0.00755 | 86.41% |
| Reordered mean | 74.56% | 72.56% | −2.00 pp | +0.01023 | 86.41% |

Across the new orders, hidden accuracy varied in 7 of 10 linked seeds, with within-seed ranges of 0 to 25 percentage points. Our prediction of order sensitivity held. The loss gap actually grew slightly. Accuracy counts which token wins, while loss measures the probability given to the correct token. Batch order affects the reported magnitude. The remaining deficit and its mechanism are unresolved. A next check would compare answer probabilities on the same patches before and after each update. These replays reuse the same test set.

原始差距全部来自种子 0 和 3。固定第 375 步的权重，只打乱最后 25 批的顺序，每个种子重复 10 次。隐藏记录后，10 个种子中有 7 个的准确率随顺序变化。平均准确率差距从 3.75 缩小到 2 个百分点，但损失差距反而略微扩大。准确率看谁排第一，损失还看模型给正确答案多少概率。训练顺序会影响结果，剩余差距的原因仍未知。下一步可以逐批跟踪同一块表面上正确答案的概率。

[Replay code](order.py) · [All paired measurements](relief/order.csv). Trial 0 is the original order. Run `python3 -m provenire.order` to regenerate the replay CSV.

## 6. Implication / 对 Provenire 的意义

Prototype a region-level evidence link. Record which patch was reviewed, the source and date, the reviewer, what was visible and any uncertainty. Keep artist intent as a separate, attributed statement. In a real system, “not visible” and “cannot assess” need separate values. No real expert reliability, authenticity, ownership or restoration decision was tested.

可以先验证一项功能：把证据关联到作品的具体三维区域。保存区域、来源、日期、核对人、观察事实和不确定性。艺术家意图单独记录并注明出处。实际系统还要区分“未见”和“无法判断”。本实验没有验证真实专家的可靠性、真伪、权属或修复决策。

Would this hold with real, independently reviewed images, gradual wear, missing records or different error rates? Those remain open. AI assisted with design, implementation and analysis.

换成真实影像、独立审核、逐渐磨损、缺失档案或不同误差率，结果是否成立仍未知。AI 协助了设计、代码和分析。

## Run / 复现

```sh
python3 -m unittest -v
python3 -m provenire.demo
python3 -m provenire.experiment
python3 -m provenire.summary
```

[XYZ generation](geometry.py) · [Training](experiment.py) · [Metrics](relief/metrics.csv) · [Tests](../test_provenire.py). The experiment replaces the CSV. To regenerate both PLYs and their preview run `python3 -m provenire.geometry` and `python3 -m provenire.figure`.
