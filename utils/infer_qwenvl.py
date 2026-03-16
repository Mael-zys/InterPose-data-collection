import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import re
from utils.analyze_results.constant_class import action_classes, object_classes, color_words, pronouns

def clean_description(desc, max_len=300):
    desc = re.sub(r'https?://\S+', '', desc)  # remove URL
    desc = re.sub(r'#\S+', '', desc)          # remove hashtag
    desc = re.sub(r'\n+', '\n', desc)         # remove empty lines
    desc = desc.strip()
    return desc[:max_len].strip() + ('...' if len(desc) > max_len else '')

def parse_action_object(text):
    action_match = re.search(r'Action Class:\s*(.+)', text)
    object_match = re.search(r'Object Class:\s*(.+)', text)
    return {
        "action": action_match.group(1).strip() if action_match else None,
        "object": object_match.group(1).strip() if object_match else None
    }

def fine_split_with_delimiters(text):
    """
    Split the input text into fine-grained segments based on:
    - sentence-ending punctuation (., ?, !)
    - commas and semicolons
    - common conjunctions (e.g., then, but, so, etc.)
    Delimiters are preserved in the result for reconstruction purposes.
    """
    pattern = re.compile(
        r'([.?!])',                            # sentence-ending punctuation
        flags=re.IGNORECASE
    )
    parts = []
    last_end = 0

    for match in pattern.finditer(text):
        start, end = match.span()
        if start > last_end:
            parts.append(text[last_end:start])   # Add the text before the delimiter
        parts.append(match.group(0))             # Add the delimiter itself
        last_end = end

    if last_end < len(text):
        parts.append(text[last_end:])            # Add remaining tail segment

    return parts

def clean_segments(segments, forbidden_regex):
    """
    Iterate over text segments and remove any that match the forbidden pattern.
    If a valid content segment is kept, also retain the following delimiter.
    """
    cleaned = []
    i = 0
    while i < len(segments):
        segment = segments[i]
        if i % 2 == 0:  # content segment
            if not forbidden_regex.search(segment):
                cleaned.append(segment.strip())
                # Preserve the following delimiter if exists
                if i + 1 < len(segments):
                    cleaned.append(segments[i + 1])
            # Else: skip this segment and its delimiter
            i += 2
        else:
            i += 1
    return ''.join(cleaned)

def clean_text_preserve_delimiters(text):
    """
    Main function to clean a given text:
    - Split the text using punctuation and conjunctions.
    - Remove any segment containing forbidden phrases (e.g., related to clothing or camera orientation).
    - Return the cleaned and reconstructed string.
    """
    forbidden_patterns = [
        r"\bwearing\b", r"\bwear\b", r"\bwears\b", r"\bin the background\b",
        r"\baway from the camera\b", r"\btowards the camera\b"
    ]
    forbidden_regex = re.compile("|".join(forbidden_patterns), flags=re.IGNORECASE)

    segments = fine_split_with_delimiters(text)
    cleaned_text = clean_segments(segments, forbidden_regex)
    return cleaned_text

class qwenvl_class:
    def __init__(self):
        # # default: Load the model on the available device(s)
        # self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        #     "Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype="auto", device_map="auto"
        # )

        # We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        )

        # default processor
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)

    # quick check before downloading the video. Using video metadata and action or caption.
    @torch.no_grad()
    def run_guess(self, image_path, title, tags, categories, duration_seconds, description, action_label=None, asr=None):
        clean_description_text = clean_description(description)

        # Build descriptive metadata text
        metadata_text = (
            f"Here is the video metadata:\n"
            f"- Title: {title}\n"
            f"- Duration (in seconds): {duration_seconds}\n"
            f"- Tags: {tags}\n"
            f"- Categories: {categories}\n"
            f"- Description: {clean_description_text}\n"
        )
        if action_label is not None and len(action_label) > 0:
            metadata_text += f"- Action label: {action_label}\n"
        if asr is not None and len(asr) > 0:
            metadata_text += f"- ASR text: {asr}\n"

        # Add clear and carefully worded questions with improved guidance
        metadata_text += (
            "\nPlease analyze the thumbnail image together with the metadata above "
            "(including title, tags, categories, description, duration, action label, and ASR text if available), and answer the following questions carefully:\n\n"

            "1. Based on all available information (image and metadata), is it possible or likely that the person's full body appears at some point in the video? (Answer 'Yes' or 'No')\n"
            "   - IMPORTANT: Answer 'Yes' in ANY of these cases:\n"
            "     * If the thumbnail already shows most of the body (legs, torso, etc.)\n"
            "     * If the action label, title, description, or ASR text suggests full-body activities (dancing, sports, walking, etc.)\n"
            "     * If the video is likely to include camera movements, different angles, or shots that would show the full body\n"
            "     * If the content is about performance, tutorials, or demonstrations where showing the full body would be relevant\n"
            "   - Consider spatial context: if the background shows sufficient space (room, stage, outdoor area), the full body is more likely to be shown\n"
            "   - Even if the thumbnail only shows upper body, answer 'Yes' if there's any reasonable chance the camera angle changes during the video\n"
            "   - Pay special attention to action labels that imply full-body movement (e.g., dancing, exercising, walking)\n"
            "   - Consider ASR text that might describe full-body actions or camera movements\n"
            "   - Only answer 'No' if it's absolutely clear that the video is strictly a close-up shot (e.g., explicitly mentioned as face-only content, makeup tutorials focused only on face)\n\n"

            "2. Based on all available information (image and metadata), does the person appear to be touching or interacting with any object or another person at any point in the video? (Answer 'Yes' or 'No')\n"
            "   - IMPORTANT: Answer 'Yes' if you see ANY of these indicators:\n"
            "     * The person is holding, touching, or using ANY object (no matter how small) in the thumbnail\n"
            "     * The action label, title, description, or ASR text mentions activities that inherently involve object interaction (e.g., cooking, playing an instrument, using tools, sports with equipment)\n"
            "     * Sports or activities that require equipment (skiing, snowboarding, riding, driving, etc.) should ALWAYS be marked 'Yes'\n"
            "     * Any indication of the person manipulating, wearing (besides basic clothing), or engaging with objects\n"
            "     * Any interaction with other people (touching, dancing with, etc.)\n"
            "   - Look carefully at the person's hands in the thumbnail - are they holding or touching anything?\n"
            "   - Pay special attention to action labels that imply object interaction (e.g., cooking, playing an instrument)\n"
            "   - Check ASR text for mentions of objects being used or interactions with others\n"
            "   - Answer 'Yes' even if the interaction seems minimal or the object is small\n"
            "   - Only answer 'No' if there is clear evidence that the person is completely empty-handed and not engaging with any objects or people throughout the video\n\n"

            "Please respond clearly with 'Yes' or 'No' to each question."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": metadata_text},
                ],
            }
        ]
        # print("guess metadata_text:", metadata_text)
        return self.run_inter(messages)
    
    # read video to check if there are interactions
    @torch.no_grad()
    def run_interaction(self, video_path, action=None, asr=None):
        prompt = ""

        if action is not None and len(action) > 0:
            prompt += f"The video is described as: {action}\n"
        if asr is not None and len(asr) > 0:
            prompt += f"Asr text: {asr}\n"

        prompt += (
            "Please analyze the video carefully and answer the following question:\n\n"
            
            "Does the human in the video physically interact with any object or another person at any point? (Answer 'Yes' or 'No')\n"
            "   - IMPORTANT: Answer 'Yes' if you observe ANY of these:\n"
            "     * The person touches, holds, uses, wears (besides basic clothing), or has contact with ANY object (no matter how small)\n"
            "     * The person performs activities that inherently involve object interaction (cooking, playing instruments, using tools, sports with equipment)\n"
            "     * Sports or activities with equipment (skiing, driving, riding, using phones/devices, etc.) should ALWAYS be marked 'Yes'\n"
            "     * Any physical contact or interaction with other people (touching, dancing with, etc.)\n"
            "     * The person manipulates or engages with furniture, structures, or built environment elements\n"
            "   - Look carefully at the person's hands and body throughout the entire video\n"
            "   - Answer 'Yes' even if the interaction seems minimal, brief, or the object is small\n"
            "   - Only answer 'No' if there is clear evidence that the person is completely empty-handed and not engaging with any objects or people throughout the video\n\n"
            
            "Answer strictly with only 'Yes' or 'No'. Do not provide explanations."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "max_pixels": 360 * 420,
                        "fps": 1.0,
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        ]

        # print("inter prompt:", prompt)
        return self.run_inter(messages)
    
    @torch.no_grad()
    def run_caption(self, video_path):
        # Messages containing a local video path and a text query
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "max_pixels": 360 * 420,
                        "fps": 10.0,
                    },
                    {
                        "type": "text",
                        "text": (
                            "**CRITICAL INSTRUCTION:** You must describe **ONLY** the body movements, positions, direct object interactions (identify the object), and action style of **the person inside the red bounding box**. If multiple people are inside the box, describe **only the most clearly visible person** (i.e., the one with the full body shown). Do **not** describe anyone outside the box.\n\n"

                            "**STRICT RULES:**\n"
                            "- Use **'The person'** as the subject for every sentence.\n"
                            "- Describe body positions (e.g., *'The person sits'*, *'The person kneels'*).\n"
                            "- Describe physical movements (e.g., *'The person raises arms'*, *'The person bends forward'*).\n"
                            "- When describing interactions with items, **identify the specific object** whenever possible (e.g., use 'The person picks up a ball', 'The person swings a hammer'). **Make a strong effort to avoid the generic term 'object'**. Identify the item based on its visual characteristics and how it is manipulated.\n"
                            "- Use the generic term 'object' *only* as an absolute last resort if the item's identity cannot be reasonably determined from its appearance or usage.\n"
                            "- Indicate action style when clear (e.g., *'The person repeatedly swings'*, *'The person slowly steps forward'*).\n"
                            "- DO NOT describe **eye gaze**, **head turning**, or **what the person is looking at**. Only describe physical body movements and posture.\n"
                            "- DO NOT infer any cognitive or perceptual actions like 'looks at', 'appears to notice', 'seems to be focused on', or 'reacts to'.\n"
                            "- **DO NOT describe minor, inconsequential, or idle body shifts** such as fidgeting, swaying, shifting weight, or adjusting stance unless they are part of a meaningful action.\n"
                            "- **DO NOT describe any clothing, fabric, logos, writing, symbols, or patterns on the person’s body or clothing.**\n"
                            "- Focus only on **clear, deliberate, and significant movements or interactions.**\n\n"

                            "**DO NOT UNDER ANY CIRCUMSTANCES:**\n"
                            "- DO NOT Describe people **outside** the red box.\n"
                            "- DO NOT Use pronouns like 'they', 'he', or 'she' — ONLY use 'The person'.\n"
                            "- DO NOT Mention **any colors whatsoever** (e.g., 'yellow', 'red', 'blue', 'green', etc.) — even for the bounding box itself.\n"
                            "- DO NOT Describe **clothing**, accessories, physical appearance, or any writing/text on clothing (e.g., 'shirt', 'hat', 'logo', 'text').\n"
                            "- DO NOT Infer intent or purpose (e.g., 'trying to', 'appears to').\n"
                            "- DO NOT Describe objects **separately** (e.g., 'A chair is nearby'). Only mention them when being acted upon.\n\n"

                            "**CORRECT EXAMPLES:**\n"
                            "- 'The person repeatedly bends forward, lifting a sledgehammer above their head and swinging it downward toward a tire on the ground.'\n"
                            "- 'The person walks forward, bends down to pick up a ball, throws it, and turns around.'\n"
                            "- 'The person sits on a chair, reaches for a cup on the table, and drinks from it.'\n\n"

                            "**INCORRECT EXAMPLES:**\n"
                            "- 'A boy in a yellow shirt picks up an object.' (mentions clothing and color)\n"
                            "- 'They lift an object and walk away.' (uses pronoun)\n"
                            "- 'The person walks and picks up an object. It seems to be a ball.' (separate sentence about the object)\n"
                            "- 'The person appears to look at someone off-screen.' (describes gaze or inferred action)\n"
                            "- 'The person slightly shifts their weight from one foot to the other.' (too minor, not a meaningful action)\n"
                            "- 'The person wears a black T-shirt with text on the back.' (mentions clothing and writing — forbidden)\n"
                            "- 'The person wearing shorts turns to the side.' (mentions clothing — forbidden)\n\n"

                            "**FINAL REMINDER — CRITICAL INSTRUCTION:** \n"
                            "1. Your description must contain NO COLOR WORDS of any kind.\n"
                            "2. Do NOT describe clothing, logos, text, fabric, or any visual appearance features.\n"
                            "3. Do NOT describe eye direction, what the person is looking at, or any perceived attention.\n"
                            "4. Do NOT describe tiny, idle, or resting-state movements unless part of a clear, meaningful action.\n"
                            "5. Before submitting, check your entire response to ensure no clothing, colors, pronouns, appearance, or inferred cognition appear.\n"
                            "6. Focus **only** on the physical movements and body positions of **the person fully visible inside the bounding box**.\n"
                            "7. Be specific when naming objects the person interacts with rather than using generic terms like 'object' whenever possible.\n"
                        ),
                    },
                ],
            }
        ]
        
        # print("caption", messages[0]["content"][1]["text"])
        response = self.run_inter(messages)
        
        # Replace pronouns
        for pronoun in pronouns:
            # Replace "They/He/She" at beginning of sentence with "The person"
            response = re.sub(r'(?<=[.!?]\s)' + pronoun + r'\b', 'The person', response, flags=re.IGNORECASE)
            
            # Replace " their/his/her arms/legs/etc" with " the arms/legs/etc"
            response = re.sub(r'\b(?:their|his|her)\s+(\w+)', r'the \1', response, flags=re.IGNORECASE)
            
            # Replace remaining pronouns with appropriate alternatives
            if pronoun.lower() in ['they', 'he', 'she']:
                response = re.sub(r'\b' + pronoun + r'\b', 'the person', response, flags=re.IGNORECASE)
            elif pronoun.lower() in ['their', 'his', 'her', 'hers']:
                response = re.sub(r'\b' + pronoun + r'\b', 'the person\'s', response, flags=re.IGNORECASE)
            elif pronoun.lower() in ['them', 'him']:
                response = re.sub(r'\b' + pronoun + r'\b', 'the person', response, flags=re.IGNORECASE)

        # Post-processing to ensure no colors appear in the caption
        # Use regex to replace color words while handling spaces properly
        for color in color_words:
            # Replace "color " with ""
            response = re.sub(r'\b' + color + r'\s', ' ', response, flags=re.IGNORECASE)
            # Replace " color" with ""
            response = re.sub(r'\s' + color + r'\b', ' ', response, flags=re.IGNORECASE)
            # Replace "color" at beginning of line or as a standalone word
            response = re.sub(r'\b' + color + r'\b', '', response, flags=re.IGNORECASE)
        
        response = clean_text_preserve_delimiters(response)
        # Fix any double spaces created during replacement
        response = re.sub(r'\s+', ' ', response)
        # Fix any spaces before punctuation
        response = re.sub(r'\s+([.,;:!?])', r'\1', response)
        # Ensure proper spacing after punctuation
        response = re.sub(r'([.?!])([^\s\n])', r'\1 \2', response)
        
        return response
    
    @torch.no_grad()
    def run_caption_new(self, video_path):
        # Messages containing a local video path and a text query
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "max_pixels": 360 * 420,
                        "fps": 10.0,
                    },
                    {
                        "type": "text",
                        "text": (
                            "**CRITICAL INSTRUCTION:** You must describe **ONLY** the body movements, positions, direct object interactions (identify the object), and action style of **the most clearly visible person in the video**. If multiple people are visible, describe **only the one whose full body is clearly shown**. Do **not** describe anyone else.\n\n"

                            "**STRICT RULES:**\n"
                            "- Use **'The person'** as the subject for every sentence.\n"
                            "- Describe body positions (e.g., *'The person sits'*, *'The person kneels'*).\n"
                            "- Describe physical movements (e.g., *'The person raises arms'*, *'The person bends forward'*).\n"
                            "- When describing interactions with items, **identify the specific object** whenever possible (e.g., use 'The person picks up a ball', 'The person swings a hammer'). **Make a strong effort to avoid the generic term 'object'**. Identify the item based on its visual characteristics and how it is manipulated.\n"
                            "- Use the generic term 'object' *only* as an absolute last resort if the item's identity cannot be reasonably determined from its appearance or usage.\n"
                            "- Indicate action style when clear (e.g., *'The person repeatedly swings'*, *'The person slowly steps forward'*).\n"
                            "- DO NOT describe **eye gaze**, **head turning**, or **what the person is looking at**. Only describe physical body movements and posture.\n"
                            "- DO NOT infer any cognitive or perceptual actions like 'looks at', 'appears to notice', 'seems to be focused on', or 'reacts to'.\n"
                            "- **DO NOT describe minor, inconsequential, or idle body shifts** such as fidgeting, swaying, shifting weight, or adjusting stance unless they are part of a meaningful action.\n"
                            "- **DO NOT describe any clothing, fabric, logos, writing, symbols, or patterns on the person’s body or clothing.**\n"
                            "- Focus only on **clear, deliberate, and significant movements or interactions.**\n\n"

                            "**DO NOT UNDER ANY CIRCUMSTANCES:**\n"
                            "- DO NOT Describe people **other than the most visible person**.\n"
                            "- DO NOT Use pronouns like 'they', 'he', or 'she' — ONLY use 'The person'.\n"
                            "- DO NOT Mention **any colors whatsoever** (e.g., 'yellow', 'red', 'blue', 'green', etc.).\n"
                            "- DO NOT Describe **clothing**, accessories, physical appearance, or any writing/text on clothing (e.g., 'shirt', 'hat', 'logo', 'text').\n"
                            "- DO NOT Infer intent or purpose (e.g., 'trying to', 'appears to').\n"
                            "- DO NOT Describe objects **separately** (e.g., 'A chair is nearby'). Only mention them when being acted upon.\n\n"

                            "**CORRECT EXAMPLES:**\n"
                            "- 'The person repeatedly bends forward, lifting a sledgehammer above their head and swinging it downward toward a tire on the ground.'\n"
                            "- 'The person walks forward, bends down to pick up a ball, throws it, and turns around.'\n"
                            "- 'The person sits on a chair, reaches for a cup on the table, and drinks from it.'\n\n"

                            "**INCORRECT EXAMPLES:**\n"
                            "- 'A boy in a yellow shirt picks up an object.' (mentions clothing and color)\n"
                            "- 'They lift an object and walk away.' (uses pronoun)\n"
                            "- 'The person walks and picks up an object. It seems to be a ball.' (separate sentence about the object)\n"
                            "- 'The person appears to look at someone off-screen.' (describes gaze or inferred action)\n"
                            "- 'The person slightly shifts their weight from one foot to the other.' (too minor, not a meaningful action)\n"
                            "- 'The person wears a black T-shirt with text on the back.' (mentions clothing and writing — forbidden)\n"
                            "- 'The person wearing shorts turns to the side.' (mentions clothing — forbidden)\n\n"

                            "**FINAL REMINDER — CRITICAL INSTRUCTION:** \n"
                            "1. Your description must contain NO COLOR WORDS of any kind.\n"
                            "2. Do NOT describe clothing, logos, text, fabric, or any visual appearance features.\n"
                            "3. Do NOT describe eye direction, what the person is looking at, or any perceived attention.\n"
                            "4. Do NOT describe tiny, idle, or resting-state movements unless part of a clear, meaningful action.\n"
                            "5. Before submitting, check your entire response to ensure no clothing, colors, pronouns, appearance, or inferred cognition appear.\n"
                            "6. Focus **only** on the physical movements and body positions of **the most clearly visible person in the video**.\n"
                            "7. Be specific when naming objects the person interacts with rather than using generic terms like 'object' whenever possible."
                        ),
                    },
                ],
            }
        ]
        
        # print("caption", messages[0]["content"][1]["text"])
        response = self.run_inter(messages)
        
        # Post-processing to remove pronouns
        # Replace pronouns
        for pronoun in pronouns:
            # Replace "They/He/She" at beginning of sentence with "The person"
            response = re.sub(r'(?<=[.!?]\s)' + pronoun + r'\b', 'The person', response, flags=re.IGNORECASE)
            
            # Replace " their/his/her arms/legs/etc" with " the arms/legs/etc"
            response = re.sub(r'\b(?:their|his|her)\s+(\w+)', r'the \1', response, flags=re.IGNORECASE)
            
            # Replace remaining pronouns with appropriate alternatives
            if pronoun.lower() in ['they', 'he', 'she']:
                response = re.sub(r'\b' + pronoun + r'\b', 'the person', response, flags=re.IGNORECASE)
            elif pronoun.lower() in ['their', 'his', 'her', 'hers']:
                response = re.sub(r'\b' + pronoun + r'\b', 'the person\'s', response, flags=re.IGNORECASE)
            elif pronoun.lower() in ['them', 'him']:
                response = re.sub(r'\b' + pronoun + r'\b', 'the person', response, flags=re.IGNORECASE)

        # Post-processing to ensure no colors appear in the caption
        # Use regex to replace color words while handling spaces properly
        for color in color_words:
            # Replace "color " with ""
            response = re.sub(r'\b' + color + r'\s', ' ', response, flags=re.IGNORECASE)
            # Replace " color" with ""
            response = re.sub(r'\s' + color + r'\b', ' ', response, flags=re.IGNORECASE)
            # Replace "color" at beginning of line or as a standalone word
            response = re.sub(r'\b' + color + r'\b', '', response, flags=re.IGNORECASE)
        
        response = clean_text_preserve_delimiters(response)
        # Fix any double spaces created during replacement
        response = re.sub(r'\s+', ' ', response)
        # Fix any spaces before punctuation
        response = re.sub(r'\s+([.,;:!?])', r'\1', response)
        # Ensure proper spacing after punctuation
        response = re.sub(r'([.?!])([^\s\n])', r'\1 \2', response)
        
        return response

    # get the action class and object class
    @torch.no_grad()
    def run_classification(self, video_path, caption):
        # Messages containing a local video path and a text query
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "max_pixels": 360 * 420,
                        "fps": 10.0,
                    },
                    {
                        "type": "text",
                        "text": (
                            f"The following video clip shows a human activity. Only focus **the person inside the red bounding box**. If multiple people are inside the box, focus **only the most clearly visible person** (i.e., the one with the full body shown)."
                            f"The provided description is: \"{caption}\".\n\n"
                            "Your task is to identify:\n"
                            "1. The **main action class** (what the person is doing).\n"
                            "2. The **main object class** (what the person is interacting with), if any.\n\n"
                            "Please follow these instructions:\n"
                            "- First, try to select the **action** and **object** from the predefined lists below.\n"
                            "- If the appropriate label is not available in the list, you may provide your own label, but use the **same format**.\n"
                            "- If object is clearly involved, but cannot identify it, return 'unknown' as the object class.\n"
                            "- If no object is clearly involved, return 'None' as the object class.\n"
                            "- If the human interacts with another person, use 'human' as the object class.\n\n"
                            "**Action Class List (prefer to choose from these):**\n"
                            f"{action_classes}\n\n"
                            "**Object Class List (prefer to choose from these):**\n"
                            f"{object_classes}\n\n"
                            "Do NOT include any background details, colors, clothing, or identity.\n"
                            "Focus only on the **motion pattern** and **interaction with objects**.\n\n"
                            "Respond strictly in the following format:\n"
                            "Action Class: <your answer>\n"
                            "Object Class: <your answer'>"
                            "Do not generate full sentences or explanations. Only return the two class labels as shown."
                        ),
                    },
                ],
            }
        ]
        return parse_action_object(self.run_inter(messages))

    @torch.no_grad()
    def run_inter(self, messages):
        # Preparation for inference
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
           
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        )
        inputs = inputs.to("cuda")

        # Inference
        generated_ids = self.model.generate(**inputs, max_new_tokens=1024)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        # print(output_text)
        return output_text

if __name__ == "__main__":
    # can only be used with one gpu
    import os 
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    test = qwenvl_class()
    
    # First part: quick check
    from utils.search_and_download_video import get_video_metadata_and_asr, download_thumbnail, clean_and_join_asr_text
    res = get_video_metadata_and_asr('https://www.youtube.com/watch?v=--GkrdYZ9Tc')
    download_thumbnail(res['thumbnail'])

    asr_structured = res['asr_structured'] if 'asr_structured' in res else None
    asr_text = clean_and_join_asr_text(asr_structured) if 'asr_structured' in res and len(asr_structured) > 0 else None
    answers = test.run_guess('thumbnail.jpg', res['title'], res['tags'], res['categories'], res['duration_seconds'], res['description'], asr=asr_text)
    print('Quick check: ', answers)

    # Second part: check interaction
    answers = test.run_interaction('output/--GkrdYZ9Tc.mp4')
    print('Prefilter: ', answers)

    # Third part: get video caption
    answers = test.run_caption('output/--GkrdYZ9Tc.mp4')
    print('Caption: ', answers)

    answers = test.run_caption_new('output/--GkrdYZ9Tc/--GkrdYZ9Tc_0.mp4')
    print('Caption: ', answers)

    # Fourth part: get action class and object class
    video_path='output/--GkrdYZ9Tc/--GkrdYZ9Tc_0.mp4'
    file = os.path.basename(video_path)
    file_index = '_'.join(file.split('.')[-2].split('_')[1:])
    root = os.path.dirname(video_path)
    text_path = os.path.join(root, f'text_{file_index}.txt')
    caption = ''
    if os.path.exists(text_path):
        with open(text_path, 'r') as f:
            caption = f.read().strip()
    answers = test.run_classification(video_path=video_path,
                                      caption=caption)
    print('Classification: ', answers)