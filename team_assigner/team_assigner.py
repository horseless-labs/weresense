from PIL import Image
import cv2

from transformers import CLIPProcessor, CLIPModel
# from transformers import AutoProcessor, AutoModelForZeroShotImageClassification

class TeamAssigner:
    def __init__(self,
                 team_1_class_name="white jersey",
                 team_2_class_name="dark jersey"):
        self.team_1_class_name = team_1_class_name
        self.team_2_class_name = team_2_class_name

        self.player_team_dict = {}

    def load_model(self):
        # Load model directly
        # self.processor = AutoProcessor.from_pretrained("patrickjohncyh/fashion-clip")
        # self.model = AutoModelForZeroShotImageClassification.from_pretrained("patrickjohncyh/fashion-clip")
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def get_player_color(self, frame, bbox):
        # bbox -> x1, y1, x2, y2
        image = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        
        classes = [self.team_1_class_name, self.team_2_class_name]

        inputs = self.processor(text=classes, images=image, return_tensors="pt", padding=True)

        outputs = self.model(**inputs)
        logits_per_image = outputs.logits_per_image # this is the image-text similarity score
        probs = logits_per_image.softmax(dim=1) # we can take the softmax to get the label probabilities

        class_name = classes[probs.argmax(dim=1)[0]]
        return class_name
    
    def get_player_team(self, frame, player_bbox, player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        player_color = self.get_player_color(frame, player_bbox)

        team_id = 2
        if player_color == self.team_1_class_name:
            team_id = 1

        self.player_team_dict[player_id] = team_id
        
        return team_id