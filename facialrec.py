import numpy as np
import argparse
import cv2
import imutils

#defines our arguments 
ap = argparse.ArgumentParser()
#sets protext which is the model architecture
ap.add_argument("-p", "--prototxt", required=True, default="model/deploy.prototxt", help="path to Caffe 'deploy' prototext file")
#sets model which is the weights for the layers
ap.add_argument("-m", "--model", required=True,default="model/res10_300x300_ssd_iter_140000.caffemodel", help="path to Caffe pre-trained model")
#the confidence we want
ap.add_argument("-c", "--confidence", type=float, default=0.5, help="minimum probility to filter weak detections")
#the path to our video
ap.add_argument("-v", "--video", required=True, default="video/facialdetection_video.mp4", help="path to video file")


#creates a dictionary of arguments
args = vars(ap.parse_args())
#grabs videos argument
cap = cv2.VideoCapture(args["video"])

check, frame = cap.read()

counter = 0

check = True

#checks how many frames are in the image
while check == True:
    
    check,frame = cap.read()
    
    if counter == 1:
        h = frame.shape[0]
        w = frame.shape[1]
        print(h,w)
        
    counter += 1

#determine total number of frames     
total_frames = counter - 1
print("there are", total_frames, "frames in the videos file")

#define video output parameters
#outputs an mp4 file
fourcc = cv2.VideoWriter_fourcc(*'mp4V')
#output as a file, 30 frames
out = cv2.VideoWriter('video/facialdetection_video.mp4', 0x7634706d, 30, (w, h))



print("loading model...")
#loads the model that we're using, architecture and weights
net = cv2.dnn.readNetFromCaffe(args["prototxt"], args["model"])


#apply facial detection
cap = cv2.VideoCapture(args["video"])
check, frame = cap.read()

#initial value of check
check = True

#frame counter
video_frame = 0

#runs till video frame is more than the total frames found before
while video_frame < total_frames:
    
	#reads in frame
    check, image = cap.read()
    
    video_frame += 1
	#shows the frame we're on 
    print(video_frame)
    


	#takes care of preprocessing which sets the blob dimensions and normalization 
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300,300)), 1.0, (300,300), (104.0,177.0,123.0))
	#passes blob through the network which obtains the detections and predictions
    net.setInput(blob)
    detections = net.forward()
    
    #loop over detections of faces

    for i in range(0,detections.shape[2]):
    	#extracts confidence of prediction
        confidence = detections[0,0,i,2]
        
        #filter out weak detections 
        if confidence > args["confidence"]:
        	#define bounding box
            bbox = detections[0,0,i, 3:7]*np.array([w,h,w,h])
            (startX,startY,endX,endY) = bbox.astype("int")

		#draws bounding box & and prints probability
            text = "{:.2f}%".format(confidence*100)
            y = startY - 10 if startY - 10 > 10 else startY + 10
            cv2.rectangle(image,(startX,startY), (endX, endY), (0,0,255),2)
            cv2.putText(image,text, (startX,y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,0,0),2)
            
	    #Creates a black box in our bbox
            image[startY:endY, startX:endX] = (0,0,0)
            
            face_area = image[startY:endY, startX:endX]
            face_area = cv2.blur(face_area, (21,21),0)

	    #replaces blur into original frame pixel by pixel
            for i in range(0, face_area.shape[1]):
                for j in range(0, face_area.shape[0]):
                    image[startY+j, startX+i] = face_area[j,i]
    
    #write frame to video file
    out.write(image)
            
cap.release()
cv2.destroyAllWindows()

#Video by PNW Production from Pixels