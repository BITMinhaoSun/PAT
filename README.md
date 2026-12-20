<p align="center">
  <img src="assets/pat.png" width="126" alt="PAT chameleon mascot">
</p>

<h1 align="center">PAT: Persona-Augmented Training<br>for Personalized LLMs</h1>

<p align="center">
  Minhao&nbsp;Sun<sup>1</sup> · Dongshuo&nbsp;Liu<sup>1</sup> · Zhijing&nbsp;Wu<sup>1,†</sup> · Xingbo&nbsp;Wang<sup>2</sup> · Yan&nbsp;Yuan<sup>1</sup> · Xian-Ling&nbsp;Mao<sup>1</sup>
  <br>
  <sup>1</sup>&nbsp;Beijing&nbsp;Institute&nbsp;of&nbsp;Technology &emsp; <sup>2</sup>&nbsp;Zhejiang&nbsp;University
  <br>
  <sub>† Corresponding author</sub>
</p>

<p align="center">
  <a href="https://bitminhaosun.github.io/PAT/"><img src="https://img.shields.io/badge/Project_Page-00776E?style=flat&amp;logo=githubpages&amp;logoColor=white" alt="Project Page"></a>&nbsp;<img src="https://img.shields.io/badge/Paper-Coming_Soon-7046B8?style=flat" alt="Paper coming soon">
  <a href="https://huggingface.co/sunminhao/Pat"><img src="https://img.shields.io/badge/Hugging_Face-Coming_Soon-FFD457?style=flat&amp;logo=huggingface&amp;logoColor=FFD457" alt="Hugging Face model weights coming soon"></a>&nbsp;<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3275A8?style=flat" alt="MIT License"></a>
</p>

## Overview

A reply can sound natural and still contradict what the speaker said earlier. **Persona-Augmented Training (PAT)** encodes relevant details from a speaker’s profile and conversation history in a *persona token* and teaches the language model how to read it.

🟢 **Construct** · Contrastive History-Response Pretraining (**CHRP**) trains the encoder to select details relevant to the current message.

🟣 **Understand** · Omni-persona Character Recognition (**OCR**) teaches the LLM to answer questions about a speaker and reconstruct profile statements.

🟠 **Use** · Attention Steering (**AS**) gives persona tokens more weight as the LLM generates a reply.

## Framework

![The PAT framework. CHRP trains the persona encoder and aggregation module. OCR trains the LLM to read persona tokens. Attention Steering emphasizes them during generation.](assets/framework.png)

**Figure 1.** The diagram shows how PAT builds and uses a persona token for one speaker. On Multi-Session Chat (MSC), the same encoder produces separate tokens for the user and the chatbot.

PAT has **two training stages**. First, CHRP brings the persona token closer to the correct reply and farther from distractors in embedding space. During OCR, the encoder and aggregation module remain frozen while only the LLM’s LoRA adapters are updated. **At inference**, AS steers selected attention heads toward both persona tokens on MSC.

## Example

### Can the model stay true to its persona?

**Respondent’s persona**

> “**I am vegan.** I eat roasted veggies and fresh fruits. I know how to eat healthy.”

**Earlier message from the respondent**

> “I do not eat anything that comes from any animals.”

**Current message from the user**

> “I keep hearing the opposite from some of my teammates. They insist I need more animal protein!”

| Method | Generated reply |
| :--- | :--- |
| ❌&nbsp;PPlug (baseline) | “I’m sure you could get a lot of protein from beans. **I’m not a vegetarian**, but I do eat a lot of beans.” |
| ✅&nbsp;**PAT** | “I’m not sure I believe them. **I’m a vegan** and I feel great!” |

Both replies address protein. Only PAT’s reply is consistent with the respondent’s stated diet.

<sub>Source · Multi-Session Chat (MSC), Session 4</sub>

---

Visit the **[PAT project page](https://bitminhaosun.github.io/PAT/)** to explore the method and experimental results.
