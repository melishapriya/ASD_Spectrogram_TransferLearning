# ASD_Spectrogram_TransferLearning
#Three transfer learning models—VGG19, EfficientNetB0, and MobileNetV2—were implemented and evaluated for Autism Spectrum Disorder image classification. Among the three models, EfficientNetB0 achieved the highest classification accuracy of 87.50%, with an F1-score of 0.889 and an AUC of 0.938, indicating superior discriminative capability. A hybrid model combining VGG19 and EfficientNetB0 through feature-level fusion was then proposed. The hybrid model achieved an accuracy of 75.00%, outperforming VGG19 and MobileNetV2 but not exceeding EfficientNetB0. The results suggest that while feature fusion successfully combined complementary representations from both networks, the limited dataset of 80 images constrained the hybrid model's ability to generalize beyond the stronger standalone EfficientNetB0 model. Future work may explore larger datasets, advanced fine-tuning strategies, and additional feature fusion techniques to further improve hybrid model performance.


#PROBLEMS FACED
#The dataset contained only 80 images (40 autistic and 40 non-autistic), which is relatively small for training deep learning models.
#After the train-validation split, only 64 images were used for training and 16 images for validation, limiting the model's learning capability.
#The dataset had limited diversity in terms of facial pose, lighting, expressions, and demographics, affecting the model's generalization.
#The number of training epochs was increased to 30 to improve model convergence and learning. However, due to the limited dataset size, further improvements in accuracy were constrained.
#Although the proposed hybrid model (VGG19 + EfficientNetB0) combined features from two powerful networks, its increased complexity required a larger dataset to outperform the standalone EfficientNetB0 model


