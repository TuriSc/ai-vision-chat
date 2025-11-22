import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import numpy as np
import cv2
from typing import Optional
from backend.config import MODEL_NAME


class VisionModel:
    def __init__(self):
        self.processor: Optional[AutoProcessor] = None
        self.model: Optional[AutoModelForVision2Seq] = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load(self):
        """Load the vision model and processor"""
        print(f"Loading model {MODEL_NAME}...")
        try:
            self.processor = AutoProcessor.from_pretrained(MODEL_NAME)
            
            model_kwargs = {
                "torch_dtype": torch.bfloat16 if self.device == "cuda" else torch.float32,
            }
            
            if self.device == "cuda":
                try:
                    model_kwargs["device_map"] = "auto"
                    model_kwargs["_attn_implementation"] = "flash_attention_2"
                except:
                    model_kwargs["_attn_implementation"] = "eager"
            
            self.model = AutoModelForVision2Seq.from_pretrained(MODEL_NAME, **model_kwargs)
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            self.model.eval()
            print(f"Model loaded successfully on {self.device}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def process_query(self, image: np.ndarray, question: str) -> str:
        """Process an image and question, return answer"""
        if self.model is None or self.processor is None:
            return "Error: Model not loaded"
        
        try:
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            system_instruction = (
                "Focus on objects being held in front of the camera. "
                "Ignore background details and people in the image. "
                "Describe only the main object(s) that are prominently displayed or held."
            )
            
            # Simplified question since we're already cropping to the object
            enhanced_question = question
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": enhanced_question}
                    ]
                },
            ]
            
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(
                text=prompt,
                images=[pil_image],
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=500,
                    do_sample=False,
                    pad_token_id=self.processor.tokenizer.eos_token_id
                )
            
            # Decode only the newly generated tokens (everything after input)
            input_length = inputs['input_ids'].shape[1]
            generated_ids_only = generated_ids[0][input_length:]
            
            # Decode the generated tokens
            response = self.processor.tokenizer.decode(
                generated_ids_only,
                skip_special_tokens=True
            ).strip()
            
            # Minimal cleaning - just remove obvious prefixes, preserve everything else
            response = self._clean_response(response, question)
            
            return response if response else "I couldn't generate a response."
            
        except Exception as e:
            return f"Error processing query: {str(e)}"
    
    def _clean_response(self, response: str, user_question: str) -> str:
        """Clean the response by removing user question, prefixes, and extra formatting"""
        if not response:
            return ""
        
        original_response = response
        response = response.strip()
        
        # Remove "Assistant:" prefix if present (only at the very start)
        if response.startswith("Assistant:"):
            response = response[10:].strip()
        elif response.startswith("assistant:"):
            response = response[9:].strip()
        elif response.startswith("ASSISTANT:"):
            response = response[10:].strip()
        
        # Only remove user question if it appears at the very start
        question_stripped = user_question.strip()
        if response.lower().startswith(question_stripped.lower()) and len(question_stripped) > 0:
            if response[:len(question_stripped)].lower() == question_stripped.lower():
                response = response[len(question_stripped):].strip()
                # Remove any leading punctuation
                response = response.lstrip(":").strip()
                response = response.lstrip("-").strip()
                response = response.lstrip(".").strip()
        
        # Remove "User:" prefix if present at start
        if response.startswith("User:"):
            response = response[5:].strip()
        elif response.startswith("user:"):
            response = response[5:].strip()
        
        # Remove leading punctuation
        response = response.lstrip(":").strip()
        response = response.lstrip("-").strip()
        response = response.lstrip(".").strip()
        response = response.lstrip(",").strip()
        
        # If we accidentally removed everything, return original
        if len(response) < 3 and len(original_response) > 3:
            return original_response.strip()
        
        return response.strip()

