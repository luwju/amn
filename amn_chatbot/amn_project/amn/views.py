from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from django.http import JsonResponse

# Load model (this may take time first run)
model_name = "mosaicml/mpt-7b-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16)

def chatbot_response(request):
    user_message = request.GET.get('message', '')
    if not user_message:
        return JsonResponse({"reply": "Hi! I’m Amn, your onboarding assistant. How can I help you today?"})

    inputs = tokenizer(user_message, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=150)
    reply = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return JsonResponse({"reply": reply})
