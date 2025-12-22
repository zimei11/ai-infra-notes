# 从KV Cache角度分析显存占用

[toc]

![image-20250922104425896](https://img.zimei.fun/image-20250922104425896.png)

## 掩码

Q：像“问题”→ 我要找谁?

K：像“索引“→ 我是谁?能不能被找到?

V：像“内容“→ 真正能提供的信息。

O:  像“编辑/整合器”一 把多个视角下得到的内容重新融合，统一成输出。

> 尽可能模拟人思考说话的过程，说大模型完全是黑盒是不合理的！



掩码则本身一直是需要的，无论训练还是推理，为了防止前面token作弊看到后面的，主要作用于QK结果矩阵[seq,seq]

![image-20250922152507158](https://img.zimei.fun/image-20250922152507158.png)

## 传统LLM推理存在的问题

原本Decoder Only的大模型在训练是没有任何问题的，但是在推理时存在问题：

无KV Cache，$Q_{1,(t-1)}$的相关计算是无意义的，“是一个好的”结果根本不需要。

![whiteboard_exported_image](https://img.zimei.fun/whiteboard_exported_image.png)



因此自然而然想到Q其实只需要输入当前token的。

但是K，V 这里又涉及到了大量的重复计算，也就是KV需要保留之前token的完整语义关系，接受完整的input信息，input ✖ k/v_proj太多的重复计算。

## KV Cache

空间换时间，KV Cache!

![whiteboard_exported_image (1)](https://img.zimei.fun/whiteboard_exported_image%20(1).png)



KV Cache 的引入，才让我们把 Decoder 的**推理流程**自然地分成了「预填充（prefill）」和「自回归（decode）」两个阶段。

## 再探掩码

KV Cache下：

推理的预填充阶段和训练是一致的。

![image-20250922153853716](https://img.zimei.fun/image-20250922153853716.png)

自回归阶段看不到大矩阵 mask，但逻辑上仍然是“masked self-attention”，主要是因为d的阶段q就只有一行(seq+1)

## ==显存占用分析==

> 显存主要被模型权重和KV Cache使用，其中模型权重一旦加载完成就是固定大小，并且在《 02 transformers基本原理 》这一章节已经详细介绍，不再赘述。而KV Cache实际显存占用受seqlen和batch以及优化方法影响

 **KV Cache 占用显存大小** 
$$
\text{KV Cache Size} 
= 2 \times \text{precision} \times n_{\text{layers}} \times d_{\text{model}} \times \text{seqlen} \times \text{batch}
$$
其中：

- **2** → 因为要存 Key 和 Value 两个矩阵；
- **precision** → 每个元素占用的字节数，比如 fp16 就是 2 bytes；
- $n_{\text{layers}}$ → Transformer 层数；
- $d_{\text{model}}$ → 每个 token 的 embedding 维度；
- $\text{seqlen}$ → 序列长度（最大上下文长度）；
- $\text{batch}$ → 批大小。

具体算一个Qwen 32B模型的KV Cache占用

> [config.json · deepseek-ai/DeepSeek-R1-Distill-Qwen-32B at main](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B/blob/main/config.json)

```shell
{
  "hidden_size": 5120,
  "num_attention_heads": 40,
  "num_hidden_layers": 64,
  "torch_dtype": "bfloat16",
  "vocab_size": 152064,
  "num_key_value_heads": 8,
}

2 x 2 x 64 x 5120 x seq x batch = 1.25MiB x seq x batch
5个Q共享一组KV，GQA: 256KiB x seq x batch

# 假设seq x batch ， 这里指定每Batch最多只能缓存4096个token , Batch为32并行粒度
1.25MiB x 4096 x32 = 160GiB 
GQA: 160GB/(40/8) = 32GB
```

## 运行时总显存

看下图，总显存占用其实就是weight+KV Cache+Others，Others可以忽略不计，所以乘以1.2系数

```
params_mem = 32B*1e9*2/(1024^3) == 60.1GiB
kv_cache_mem = 32GiB
total_vram = (params_mem+kv cache mem)*1.2 = 110.5GB
```

![image-20250922155712227](https://img.zimei.fun/image-20250922155712227.png)

实际工程中使用时，会有参数指定GPU最大利用率，分配完权重后，剩下的显存全部给到KV Cache。

不够怎么办？卸载，重计算

模型结构上的优化，GQA,MLA来节约KV Cache的存储

## libtorch

介绍Libtorch的使用

【Flash Attention学习过程【详】解（已完成！）】 https://www.bilibili.com/video/BV1FM9XYoEQ5/?share_source=copy_web&vd_source=48d877d78d93398436b02e9a789954d1

## 附录

> [大模型中 KV Cache 原理及显存占用分析_kvcache和显存关系-CSDN博客](https://blog.csdn.net/muyao987/article/details/140364179)

如图，当新生成的 token x 进到模型计算 Attention 时（Q只需要用新token x laynorm后的输入，KV依旧需要之前所有token的输入），先分别乘上参数矩阵$W_q、W_k、W_v $得到向量 $Q$（输入是一行，输出是一行），以及矩阵 $K$、$V$。然后根据下面公式计算当前 token 跟前面 tokens 的注意力权重（为了简化，不考虑多头 MHA）。  ![image-20250922110343699](https://img.zimei.fun/image-20250922110343699.png)

自回归生成过程中，K和V矩阵并没有太大变化，比如下图中 cold 这个词对应了 K 的某一列和 V 的某一行，算完就放那里不再变了。  

![image-20250922154617757](https://img.zimei.fun/image-20250922154617757.png)

轮到生成 chill 这个词时，其实只需要在原始 K 矩阵追加一列，原始 V 矩阵追加一行，而没必要每生成一个 token 都重新计算一遍 K、V 矩阵，这便是 `KV Cache` 的意义。