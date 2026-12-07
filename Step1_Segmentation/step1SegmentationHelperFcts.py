
def runCellposeSegmentation(filePath, userInputList, saveFolder):
    import torch    
    from skimage.io import imsave
    import tifffile as tiff
    from cellpose import models, io
    from alive_progress import alive_bar
    import numpy as np
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning, message=".*low contrast image*")
    if userInputList.verboseMessages:
        if torch.cuda.is_available():
            print("cellpose is running on the GPU") 

    fileNames = list(filePath.glob("*.tif"))
    print("number of files: " + str(len(fileNames)))    
    model = models.CellposeModel(gpu=True)

    with alive_bar(len(fileNames)) as bar:
        for file in fileNames:
            tmpHyperstack = tiff.imread(file)
            if tmpHyperstack.ndim == 4:
                channelIndex = [i for i, dim in enumerate(tmpHyperstack.shape) if dim <= 5]
                tmpHyperstack = np.moveaxis(tmpHyperstack, channelIndex, 0)
            if tmpHyperstack.ndim == 3:
                tmpHyperstack = tmpHyperstack[np.newaxis, ...]
                userInputList.segmentationChannel = 0

            tmpFile = tmpHyperstack[userInputList.segmentationChannel,userInputList.cropStart:userInputList.cropEnd,:,:]
            tmpHyperstack = tmpHyperstack[:,userInputList.cropStart:userInputList.cropEnd,:,:]
            name = file.stem
            # channelPositiveCrops is created once in sortCellCropsByChannelSignal
            
            
            imageSaveFolder = saveFolder.joinpath(f"img_{name}")
            imageSaveFolder.mkdir(exist_ok = True)
            tmpHyperName = imageSaveFolder.joinpath(file.name)
            tiff.imwrite(tmpHyperName, tmpHyperstack)
            tiff.imwrite(imageSaveFolder.joinpath(f"{name}_ch{userInputList.segmentationChannel}crop.tif"), tmpFile)

            if userInputList.normalizeImages:
                if userInputList.normalizationMethod == "5-95":
                    tmpImgScaled = run5_95_normalization(tmpImg)
                    imageSaveName = imageName.with_stem(imageName.stem + "_norm595")
                    imsave(imageSaveFolder / imageSaveName, tmpImgScaled)
                    tmpFile = tmpImgScaled
                if userInputList.normalizationMethod == "asinh":
                    tmpImgScaled = run_asinh_normalization(tmpImg)
                    imageSaveName = imageName.with_stem(imageName.stem + "_normAsinh")
                    imsave(imageSaveFolder / imageSaveName, tmpImgScaled)
                    tmpFile = tmpImgScaled

            if userInputList.verboseMessages:
                print(f"working on...{name}")
                print("Now running cellpose SAM...")   
                print(f"flow_threshold: {userInputList.flow_threshold}")
                print(f"cellprob_threshold: {userInputList.cellprob_threshold}")
                print(f"tile_norm_blocksize: {userInputList.tile_norm_blocksize}")
                print(f"minSize: {userInputList.min_size}")
                print(f"zAxis: {userInputList.z_axis}")

            flow_threshold = userInputList.flow_threshold
            cellprob_threshold = userInputList.cellprob_threshold
            tile_norm_blocksize = userInputList.tile_norm_blocksize
            minSize = userInputList.min_size
            zAxis = userInputList.z_axis

            masks, flows, styles = model.eval(tmpFile, batch_size=128, 
                                    flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
                                    do_3D=True, z_axis = zAxis,
                                    min_size = minSize,
                                    normalize={"tile_norm_blocksize": tile_norm_blocksize}) # type: ignore
            if userInputList.verboseMessages:
                io.logger_setup()
 
            cropFolderName = imageSaveFolder.joinpath("crops")
            cropFolderName.mkdir(exist_ok = True)
            maskFolderName = imageSaveFolder.joinpath("maskCropsCellpose")
            maskFolderName.mkdir(exist_ok = True)

            imsave(imageSaveFolder.joinpath(f"{name}_CellposeMasks.tif"), masks)

            if userInputList.verboseMessages:
                print("cropping out individual cells now...")

            cropDictionary, maskDictionary, avgVolume = cropOutCellsFromMask(masks, tmpHyperstack, userInputList.buffer, imageName=name)

            for key, crop in cropDictionary.items():
                saveName = cropFolderName.joinpath(f"{key}.tif")   
                tiff.imwrite(saveName, crop, imagej=True) 
            
            for key,crop in maskDictionary.items():
                saveName = maskFolderName.joinpath(f"{key}.tif")               
                imsave(saveName, crop)

            ##now let's generate a bounding box image from the cellpose masks....
            boundingBoxImage = addBoundingBox(cellPoseMaskFile=masks, cropFolderLoc=cropFolderName, buffer=userInputList.buffer)
            imsave(imageSaveFolder.joinpath(f"{name}_boundingBox.tif"), boundingBoxImage)
            bar()
    

def run5_95_normalization(image):
    import numpy as np
    low, high = np.percentile(image, (5, 95))
    image_scaled = np.clip((image - low) / (high - low), 0, 1)
    return image_scaled


def run_asinh_normalization(image):
    import numpy as np
    low, high = np.percentile(image, (25, 98))
    #clip the bottom 25 and the top 2 percentiles to reduce outlier influence, then apply asinh and rescale to [0,1]
    image = np.clip(image, low, high)
    image_asinh = np.arcsinh(image)
    image_scaled = (image_asinh - np.min(image_asinh)) / (np.max(image_asinh) - np.min(image_asinh))
    return image_scaled


def cropOutCellsFromMask(maskImg, cellImg, buffer, imageName):
    import numpy as np
    from scipy import ndimage

    volumeList = []

    cropDictionary = {}
    maskDictionary = {}

    if cellImg.ndim == 4 and cellImg.shape[-1] < 5:
        cellImg = np.transpose(cellImg, (3, 0, 1, 2))
    if cellImg.ndim == 3:
        cellImg = cellImg[np.newaxis, ...]

    label_slices = ndimage.find_objects(maskImg)
    if label_slices is None:
        return cropDictionary, maskDictionary, np.nan

    for cropNumber, slc in enumerate(label_slices, start=1):
        if slc is None:
            continue
        zsl, ysl, xsl = slc
        sub = maskImg[zsl, ysl, xsl]
        if sub.size == 0:
            continue
        local_nz = np.nonzero(sub)
        nonZeroList = (
            local_nz[0] + zsl.start,
            local_nz[1] + ysl.start,
            local_nz[2] + xsl.start,
        )
        zLow, zHigh, yLow, yHigh, xLow, xHigh = addBufferToCrop(
            nonZeroList, buffer, maskImg
        )
        cellName = imageName + "_cell_crop_" + str(cropNumber)
        cropDictionary[cellName] = cellImg[
            :, zLow:zHigh, yLow:yHigh, xLow:xHigh
        ]
        maskCrop = (maskImg[zLow:zHigh, yLow:yHigh, xLow:xHigh] == cropNumber).astype(
            np.uint8
        )
        maskDictionary[cellName + "_CellposeMask"] = maskCrop
        volumeList.append(calcVolume(maskCrop, 1, 1))

    avgVolume = np.median(volumeList) if volumeList else np.nan

    return cropDictionary, maskDictionary, avgVolume



def countNonZeroSlices(cellCropMask):
    import numpy as np
    nonZeroSlices = 0
    for zSlice in range(0,cellCropMask.shape[0]):
        if np.any(cellCropMask[zSlice,:,:] == 1):
            nonZeroSlices += 1
    return nonZeroSlices


def calcVolume(maskCrop, xySpace, zSpace):
    import numpy as np
    pixelVolume = np.count_nonzero(maskCrop)
    umVolume = pixelVolume * xySpace* zSpace
    
    return umVolume

def addBufferToCrop(nonZero,buffer,origMasks):
    import numpy as np

    zmin, ymin, xmin = (ax.min() for ax in nonZero)
    zmax, ymax, xmax = (ax.max() for ax in nonZero)

    zpad = buffer / 2
    ypad = buffer
    xpad = buffer

    z_low  = np.clip(zmin - zpad, 0, origMasks.shape[0])
    z_high = np.clip(zmax + zpad, 0, origMasks.shape[0])

    y_low  = np.clip(ymin - ypad, 0, origMasks.shape[1])
    y_high = np.clip(ymax + ypad, 0, origMasks.shape[1])

    x_low  = np.clip(xmin - xpad, 0, origMasks.shape[2])
    x_high = np.clip(xmax + xpad, 0, origMasks.shape[2])

    return tuple(map(int, (z_low, z_high, y_low, y_high, x_low, x_high)))



def addBoundingBox(cellPoseMaskFile, cropFolderLoc, buffer):
    import numpy as np
    from scipy import ndimage

    print("creating bounding box image now...")
    print(cropFolderLoc)

    boxImage = np.zeros(cellPoseMaskFile.shape, dtype=cellPoseMaskFile.dtype)
    label_slices = ndimage.find_objects(cellPoseMaskFile)
    if label_slices is None:
        return boxImage

    for maskNumber, slc in enumerate(label_slices, start=1):
        if slc is None:
            continue
        zsl, ysl, xsl = slc
        sub = cellPoseMaskFile[zsl, ysl, xsl]
        local_nz = np.nonzero(sub)
        nonZeroList = (
            local_nz[0] + zsl.start,
            local_nz[1] + ysl.start,
            local_nz[2] + xsl.start,
        )
        boundingBox = addBufferToCrop(nonZeroList, buffer=buffer, origMasks=cellPoseMaskFile)
        boxImage = addOutlineCrop(boxImage, boundingBox, maskNumber)

    return boxImage


def addOutlineCrop(boundingBoxImage, boundingBox, cellNumber):
    import numpy as np

    boundingBoxImageUpdate = boundingBoxImage  # draw in place; caller passes a fresh array
    zLow, zHigh, yLow, yHigh, xLow, xHigh = boundingBox
    y_top = yHigh - 1 if yHigh == boundingBoxImage.shape[1] else yHigh
    x_right = xHigh - 1 if xHigh == boundingBoxImage.shape[2] else xHigh

    for z in range(zLow, zHigh):
        sl = boundingBoxImageUpdate[z]
        sl[yLow, xLow:xHigh] = cellNumber
        sl[y_top, xLow:xHigh] = cellNumber
        sl[yLow:yHigh, xLow] = cellNumber
        sl[yLow:yHigh, x_right] = cellNumber
    return boundingBoxImageUpdate


