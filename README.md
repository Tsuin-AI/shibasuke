# Shibasuke 1.0

**Shibasuke** is Tsuin's open-source Cognitive AI Twin: a personal AGI that thinks and acts like you, running entirely on your own machine.

It runs on any 3B or 7B model you host yourself, on macOS or Linux.

---

## Minimum hardware

| Platform | Processor | Memory | Storage |
| --- | --- | --- | --- |
| **Linux** | NVIDIA GPU with 16GB VRAM | 16GB RAM | 32GB free |
| **macOS** | Apple M4 or newer | 48GB unified memory | 32GB free |

Machine can't run it? See our [Pro cloud plan](https://www.tsuin.ai/pricing?utm_source=github&utm_medium=social&utm_campaign=1212_2026_launch&utm_content=shibasuke_readme).

---

## Training your twin

### What your twin can do on day one

Shibasuke 1.0 learns your knowledge base and captures your thought process. It comes with the **Software Engineer Skill**. If you're a developer, it captures your past decisions, reasoning and intent when you fix a bug at 3am, so you can sleep soundly knowing your twin will tell you the trade-offs 5 months later.

### How your twin learns

We created a training algorithm called **RLPF: Reinforcement Learning from Personal Feedback**.

By using *Error correction*:

1. You ask your twin about a subject.
2. Your twin drafts something the way it thinks you would.
3. You correct it with your own thinking, and say why.
4. It trains your correction, and your reasoning, into its own model.

RLPF learns from one person (you) and fine-tunes itself.

Want to know how your twin learns without forgetting? Read [our research](https://www.tsuin.ai/research?utm_source=github&utm_medium=social&utm_campaign=1212_2026_launch&utm_content=shibasuke_readme).

---

## Roadmap

### Think like you now

**Current version:** Shibasuke 1.0 learns how you think, your knowledge and the way you reason. So if you always prepare an interview with the same five questions, your twin learns to draft that plan just like you.

### Act like you next

**Next version:** your twin starts to act like you. A sneak peek where your twin works on tasks just like you. It writes the plan the way you would, then uses the CLI to meta-prompt Claude, OpenAI and other AI tools to carry it out.

We call it **meta-prompting**: AI prompting AI, the way you would have.

Here's a developer preview:

![Developer preview: the D2 twin answering "What is RLPF and why did you use it instead of plain fine-tuning?"](assets/developer-preview.webp)

---

## Contributing

We welcome contributions of all kinds: bug reports, feature ideas, docs, and code.

More info will be added. 

---

## License

Shibasuke is released under the [BSD 4-Clause License](LICENSE).

If you mention features or use of this software in advertising materials, the license requires this acknowledgement:

> This product includes software developed by 双tsuin.ai.

---

## Community

- 💬 Join our [Discord server](https://discord.gg/EjE4fdwwpP) and [Reddit community](https://www.reddit.com/r/Tsuin/)
- 📣 Follow us on [LinkedIn](https://www.linkedin.com/company/tsuin-ai) and [Instagram](https://www.instagram.com/tsuin.ai/)
- 🎙️ Watch us on [YouTube](https://www.youtube.com/@theminiceopodcast)
- 🌐 Visit [tsuin.ai](https://www.tsuin.ai)

---

Enjoy training your own twin,<br>
<img src="assets/tsuin-shiba.png" alt="Shiba mascot eating a cookie, with the tsuin.ai logo" width="50">
