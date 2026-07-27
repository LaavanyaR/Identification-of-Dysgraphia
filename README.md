DysNet-H is a hybrid Artificial Intelligence framework designed for the early detection of dysgraphia—a learning disability that affects handwriting quality, motor coordination, and writing fluency in students. The project combines the strengths of deep learning and handcrafted feature engineering to provide accurate, interpretable, and real-time handwriting analysis.

Unlike traditional deep learning approaches that rely solely on learned representations, DysNet-H extracts both CNN-based deep features and domain-specific handcrafted handwriting features such as stroke characteristics, edge density, shape descriptors, and intensity statistics. These complementary features are fused into a single representation and classified using a Random Forest model, resulting in an overall accuracy of 98.15%.

To improve transparency and user trust, the system incorporates Explainable AI (XAI) techniques, including Grad-CAM and SHAP, allowing users to visualize the handwriting regions and features that influence the model's predictions. This makes the framework more suitable for educational and clinical environments where explainability is essential.

The model is deployed as a lightweight Streamlit web application, enabling teachers, therapists, and researchers to upload handwriting samples, obtain instant predictions, visualize explanatory heatmaps, and receive confidence scores without requiring advanced hardware or technical expertise.

DysNet-H aims to support early screening and intervention, helping educators identify students who may require additional assessment and personalized learning support. By combining high predictive performance with explainable decision-making, the project contributes toward more accessible and inclusive educational technologies
