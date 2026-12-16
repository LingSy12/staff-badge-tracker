# Staff badge detection and tracking

Python and OpenCV implementation for overhead video. See the [assessment report](FootfallCam_AI_Evaluation.docx), [sample video](sample.mp4) and [frame-by-frame results](sample_results/frames.csv).

## Detection examples

| Light shirt | Brief occlusion | Dark jacket |
|:---:|:---:|:---:|
| ![Green box on the light shirt](images/frame-430.png) | ![Amber tracking estimate](images/frame-879.png) | ![Green box on the dark jacket](images/frame-1022.png) |
| Frame 430 · (524, 628) | Frame 879 · (519, 683) | Frame 1,022 · (552, 116) |

Green boxes show direct badge matches. Amber shows an estimated position from optical flow. The crops use coordinates from the full 960 × 720 image, measured from its top left.

Of 1,341 frames, the tracker found **170 direct matches** and **448 additional tracked positions**. The remaining 723 frames are unconfirmed. These counts describe coverage on the sample used to choose the templates.

## Run the detector
Clone or download this repository to a writable directory. Open Command Prompt in the
project folder. Use 64-bit Python 3.11, then run these commands.

    python -m pip install -r requirements.txt
    python detect.py sample.mp4 --preview

Once dependencies are installed, processing runs offline on
the CPU. Omit --preview for CSV only. If Windows uses the Python
launcher, substitute py -3.11 for python in both commands.

New recording, same badge
-------------------------
    python detect.py "C:\Videos\new_video.mp4" --preview

The default target.npz holds four small badge crops and their relative
widths. No timestamps, coordinates or frame ranges are loaded. This
method assumes a fixed camera and at most one moving badge wearer.
It scans every frame. The sample_results folder is for reference only.

New badge or substantially different scale
-----------------------------------------
    python detect.py "C:\Videos\other.mp4" --select --preview

Use the slider to locate a clear badge. Press S to open the crop window.
Draw a box around the pattern with a small margin of shirt. Press Enter
to accept the crop, or C to cancel that crop. Return to the slider and
repeat for other angles. Press Enter in the slider window to finish.
Choose up to six samples. Esc in the slider window cancels selection.
Only the images and sizes are used. The scan begins at frame zero.

Reuse your own samples later with the following command.
    python detect.py "next.mp4" --target "my_results\target.npz" --preview

Output
------
Each run creates a new timestamped folder in the working directory.
Use --out my_results to specify a new output directory instead.
Keep about 260 MB free per minute of 25 fps footage for the temporary
grayscale cache, plus room for the optional annotated video.

frames.csv       One row per frame. "frame" is zero-based. "frame_1based"
                 is the same index plus one. Times assume a constant fps.
                 x and y give the tag centre in original pixels relative to
                 the top left, increasing right and down. A match is a
                 motion-supported template hit. A tracked point is an
                 estimate. A zero presence flag means unconfirmed, with
                 blank coordinates. Match scores are correlations.
intervals.csv    Consecutive marked frames, both endpoints included.
target.npz       Reusable reference crops and relative widths.
review.mp4       Optional silent video. Green shows direct matches and
                 amber shows tracking estimates.

Implementation
--------------
detect.py loads samples, scores candidate patches and exports results.
motion.py verifies groups of moving matches and combines forward and
backward Lucas-Kanade tracks. The default level is Balanced. Optional
--level Strict or --level Flexible changes candidate acceptance.

Reproduction check
------------------
The supplied sample.mp4 with default options yielded 1,341 rows,
170 matches, 448 tracked positions and 723 unconfirmed frames.
Compare your output with sample_results. Small numerical differences
are possible on different OpenCV builds. The templates were chosen
from the same clip. Review uncertain areas visually before relying on
any track. A stationary wearer or a small rotated tag may be missed.

