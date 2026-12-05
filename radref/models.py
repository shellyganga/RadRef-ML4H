"""Lazy optional model adapters. No weights are loaded on import."""


class MedGemma:
    def __init__(self, model="google/medgemma-27b-it", revision="main", device="cuda"):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model, revision=revision)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                model,
                revision=revision,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            .eval()
            .to(device)
        )
        tok = self.processor.tokenizer

        def ids(words):
            return sorted(
                {
                    t[0]
                    for w in words
                    if len(t := tok.encode(w, add_special_tokens=False)) == 1
                }
            )

        self.yes = ids(["Yes", " yes", "Yes.", " yes."])
        self.no = ids(["No", " no", "No.", " no."])
        if not self.yes or not self.no:
            raise ValueError("No single-token Yes/No variants")

    def p_yes(self, path, question):
        from PIL import Image

        with Image.open(path) as source:
            image = source.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image", "image": image},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]
        return float(
            self.torch.softmax(
                self.torch.stack([logits[self.yes].max(), logits[self.no].max()]), dim=0
            )[0]
        )


class RadVLM:
    def __init__(self, model, revision="main", device="cuda"):
        import torch
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model, revision=revision)
        self.model = (
            LlavaOnevisionForConditionalGeneration.from_pretrained(
                model,
                revision=revision,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
            )
            .eval()
            .to(device)
        )

    def describe(self, path, prompt, seed):
        from PIL import Image
        from transformers import set_seed

        set_seed(seed)
        with Image.open(path) as source:
            image = source.convert("RGB")
        conv = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}, {"type": "image"}],
            }
        ]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True)
        inputs = self.processor(
            images=image, text=text, return_tensors="pt", padding=True
        )
        inputs = {
            k: (
                v.to(self.model.device, dtype=self.torch.float16)
                if v.dtype.is_floating_point
                else v.to(self.model.device)
            )
            for k, v in inputs.items()
        }
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=50,
            )
        # Decode only newly generated tokens; never parse the user's prompt as image evidence.
        return self.processor.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
