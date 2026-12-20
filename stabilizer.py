from collections import deque, Counter

#makes the box steady
class BoxSmoother:
    def __init__(self, alpha=0.4, max_missed=5, jump_distance=100):
        self.alpha = alpha
        self.max_missed = max_missed
        self.jump_distance = jump_distance
        self.box = None
        self.missed = 0

    def update(self, new_box):
        # no hand detected: keep the old box for a few frames so it doesn't blink
        if new_box is None:
            self.missed += 1
            if self.missed > self.max_missed:
                self.box = None
            return self.box

        self.missed = 0

        #First hand detection, or hand jumped far
        if self.box is None or self.hand_jumped(new_box):
            self.box = list(new_box)
        else:
            # moving average: mix the new box with the old one
            for i in range(4):
                self.box[i] = self.alpha * new_box[i] + (1 - self.alpha) * self.box[i]

        return self.box

    def hand_jumped(self, new_box):
        old_x = (self.box[0] + self.box[2]) / 2
        old_y = (self.box[1] + self.box[3]) / 2
        new_x = (new_box[0] + new_box[2]) / 2
        new_y = (new_box[1] + new_box[3]) / 2
        return abs(new_x - old_x) > self.jump_distance or abs(new_y - old_y) > self.jump_distance

#makes the letter steady
class LabelVoter:
    def __init__(self, window=10, min_votes=6):
        self.history = deque(maxlen=window)
        self.min_votes = min_votes
        self.current = None

    def update(self, label):
        self.history.append(label)
        top_label, votes = Counter(self.history).most_common(1)[0]

        # only change the letter when one letter clearly wins the vote
        if votes >= self.min_votes:
            self.current = top_label

        return self.current
