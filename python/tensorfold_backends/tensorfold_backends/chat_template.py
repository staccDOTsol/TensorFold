"""Turn a user string into the model's chat prompt. `--raw` skips this."""


def render_chat(template, prompt):
    """Render one user turn. Jinja runs when it is installed; otherwise the common markers do."""
    if not template:
        return None
    messages = [{"role": "user", "content": prompt}]
    try:
        import jinja2
        return jinja2.Template(template).render(
            messages=messages, add_generation_prompt=True, bos_token="", eos_token="",
        )
    except Exception:
        return _markers(template, prompt)


def apply_prompt(tokenizer, prompt, template=None, raw=False):
    """Chat-template the prompt. A raw prompt, or a model with no template, is unchanged."""
    if raw or not prompt:
        return prompt
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered:
                return rendered
        except Exception:
            pass
    template = template or getattr(tokenizer, "template", None) or getattr(tokenizer, "chat_template", None)
    rendered = render_chat(template, prompt) if template else None
    return rendered if rendered else prompt


def _markers(template, prompt):
    if "<|im_start|>" in template:
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    if "<|start_header_id|>" in template:
        return (
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    if "<start_of_turn>" in template:
        return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    return None
