# transformers基本常识

> 本文从模型推理的角度梳理原理，着重推理的数据计算与模型加载。对于transformers的具体理论请看论文原文。

[toc]

## 1. 可视化的GPT模型结构推理流程图

使用 [LLM Visualization](https://bbycroft.net/llm) 网站进行交互式可视化学习。
 这个网站展示了大语言模型的内部结构和运行过程。

> NanoGPT 是 **Andrej Karpathy** 发布的一个极简实现版 GPT 训练框架，用于帮助大家从头理解并训练一个小规模的 Transformer 语言模型。它的特点是代码量非常少（几百行 Python），但保留了 GPT 训练和推理的完整关键逻辑，因此非常适合作为学习大模型原理的入门项目。





模型参数。其中比较重要的比如deepseek-r1:1.5b, qwen:7b, llama:8b，这里的 1.5b, 7b、8b 代表什么?b 是英文的 billion，意思是十亿，7b 就是 70 亿，70b 就 是 700 亿（700亿是指大模型的权重参数 weight+bias的总量）

![image-20250921173811277](https://img.zimei.fun/image-20250921173811277.png)

700亿个参数，如果每个参数是BF16格式的，那么整个权重文件的大小，就是数量 乘 单个数据大小（700亿 × 2字节（BF16,16bit,2Byte))

> 下面以*nano-gpt*为例子，他有 85,000 parameters ，每个参数为**float32 (4 字节/参数)**，可以计算出权重文件大小：
> $$
> 85,000 \times 4 = 340,000 \text{ 字节}
> $$
> 换算：
>
> - 以 **MB** 计：
>   $$
>   340,000 / 1{,}000{,}000 \approx 0.34 \,\text{MB}
>   $$
>
> - 以 **MiB** 计：
>   $$
>   340,000 / 1{,}048{,}576 \approx 0.32 \,\text{MiB}
>   $$



> MB与MiB区别 ?
>
> **MB (megabyte)** = 1,000,000 字节（十进制，国际单位制，常见于硬盘/网络带宽标注）
>
> **MiB (mebibyte)** = 1,048,576 字节（2^20，二进制，常见于操作系统显示内存大小）
>
> 实际使用中，MB和MiB经常混用

## 2 模型结构的三种类型

![image-20250921175136234](https://img.zimei.fun/image-20250921175136234.png)

1. **仅解码器模型 (Decoder-only)**
   - 典型代表：GPT 系列、LLaMA、DeepSeek。
   - 特点：只做自回归预测（下一个 token）。
   - 优势：适合文本生成。
2. **仅编码器模型 (Encoder-only)**
   - 典型代表：BERT、RoBERTa。
   - 特点：双向编码，能看到上下文所有 token。
   - 优势：适合分类、检索、理解类任务。
3. **编码器-解码器模型 (Encoder-Decoder, Seq2Seq)**
   - 典型代表：T5、BART、机器翻译的 Transformer。
   - 流程：编码器读取输入序列 → 解码器逐步生成输出序列。
   - 优势：适合翻译、摘要、问答等“输入到输出”的任务。

现在主要以Decoder-only模型为主

## 3. 推理与训练的区别（以及掩码的作用）

> Decoder-only (GPT)

![image-20250921173905653](https://img.zimei.fun/image-20250921173905653.png)

- **训练 (Training)**
  
  - 输入：是一段完整的文本序列。
  - 目标：学习在某个位置的 token 应该是什么（即“预测下一个词”）。
  - 掩码 (Mask)：
    - **自回归掩码 (causal mask)**：确保模型在预测当前位置时，只能看到当前位置之前的 token，而不能“偷看”后面的答案。
    - **填充掩码 (padding mask)**：避免模型把补齐的 `<pad>` 位置当作真实输入。
  
- **推理 (Inference)**
  
  推理与训练不同，分为两个阶段，预填充与自回归
  
  - 输入：一个起始提示 (prompt)。
  - 过程：模型逐步预测下一个 token，每次生成一个新 token，再将它追加到输入中，继续推理。
  - 掩码：同样需要 **自回归掩码**，保证 Prefill 阶段生成的每个 token 只依赖前文，Decode阶段没有后文，但常常**继续传掩码**，只做padding等

## 4. 模型关键机制解析

- **权重的作用**
   模型中的参数（权重矩阵）存储了语言知识，它们决定了输入向量如何被转换、组合，最终影响预测结果。
   
- **KV Cache（Key-Value 缓存）**
  - 问题：推理时每生成一个新 token，注意力机制都需要重新计算前面所有 token，非常耗时。
  
  - 解决：保存前面 token 的 **Key 和 Value 向量**，下次生成时直接复用，不用重复计算。
  
  - 效果：极大提升推理速度和效率。
  
    > ## 🕰️ 时间线
    >
    > 1. **2017 – Transformer 论文**
    >    - 介绍了 self-attention，但没有“缓存”概念。
    >    - 训练和推理都是全量 attention，每一步都要重新计算 1..t 的所有 K/V，复杂度 $O(t^2)$。
    > 2. **2018–2019 – GPT 系列早期实现**
    >    - OpenAI GPT-1 (2018) 和 GPT-2 (2019) 在推理时，就已经在代码里实现了 **past / cached states**，也就是后来的 KV cache。
    >    - 在 GPT-2 的 [OpenAI 官方代码](https://github.com/openai/gpt-2) 里有 `past` 参数，存储前一步的 K/V。
    >    - 论文里虽然没有单独起名叫 “KV cache”，但已经描述了 “reuse hidden states from previous time steps”。
    > 3. **2020 – HuggingFace Transformers**
    >    - 在实现中统一称为 `past_key_values`，并普及开来。
    >    - 从此社区广泛用 “KV cache” 这个名字。
    > 4. **2022–2023 – 大模型推理加速**
    >    - KV cache 逐渐成为**核心优化**，特别是 GPT-3、ChatGPT 之后，推理效率对话体验至关重要。
    >    - 同期出现了很多 **KV cache 优化** 工作（如 paged KV cache、flash-attention 与 KV cache 结合等）。
  
- **Token 化的必要性**
  
  - 模型不能直接理解原始文本（汉字、英文单词）。
  - 需要通过 **分词器 (Tokenizer)** 将文本分解为 token（子词/字节单元），再转化为数字 ID，才能进入模型。
  
- **数值计算的核心：矩阵乘法**
  - 模型内部几乎所有计算都可以归结为 **矩阵乘 (Matrix Multiplication)**：
    - Embedding 查表 = 矩阵行索引
    - 注意力计算 = Query × Key^T
    - 前馈网络 = 输入 × 权重矩阵
  - 因此，GPU/加速器能高效并行矩阵乘法，是大模型的运行基础。

