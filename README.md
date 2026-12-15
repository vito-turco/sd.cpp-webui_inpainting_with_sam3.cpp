# sd.cpp-webui_inpainting_with_sam3.cpp
<p align="center">
<img width="1024" height="1024"  src="assets/screenshot.png" />
</p>

This is a fork of [daniandtheweb/sd.cpp-webui](https://github.com/daniandtheweb/sd.cpp-webui), in which I implemented a dedicated section, in img2img tab, for generating masks using PABannier's sam3.cpp, while also adding the option to refine these masks—or create them from scratch—using a brush tool. I’ve also kept the original interface, which allows for separate uploads of the input image and the mask, giving users the flexibility to choose their preferred workflow. 
There is also the possibility to merge more than one mask before extracting the final binary mask, to choose the sam3.cpp model and the inference parameters, to dilate, blur and erode the mask. Finally, the possibility to invert the mask (i.e. foreground->background) is included.

It is just into a prototyping state right now, so  feel free to issue any bug you may encounter or suggest improvements. 

The only dependency I added is requests to run the segmentation with SAM3.cpp server.

You'll need to compile the binaries for sam3.cpp following the instructions in [PABannier/sam3.cpp](https://github.com/PABannier/sam3.cpp) and put the server binary into the project root folder, as you would do for the sd.cpp binaries.
Moreover, you need to download SAM3.cpp weights and put them into models/sam folder. 

The license is the same as that of the original repos, with the addition of SAM's terms of use.

### Future development
* Multiclass masking with SAM: introduce the possibility to add instances of different classes to the final binary mask.
* Enabling CUDA inference with sam3.cpp server. When compiling with  CUDA support, I get the error "ggml_cuda_graph_evaluate_and_capture: op not supported node_18 (WIN_PART)", which seems to suggest that Window Partition function is not implemented with CUDA support in the main branch of ggml right now. If you manage to get it working, you can take advantage of CUDA acceleration by simply modifying the run command at the beginning of sam_utils.py.

### Credits
Thanks to [daniandtheweb/sd.cpp-webui](https://github.com/daniandtheweb/sd.cpp-webui) and [PABannier/sam3.cpp](https://github.com/PABannier/sam3.cpp) for their great job.

