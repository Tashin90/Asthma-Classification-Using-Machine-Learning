

packages <- c("ggplot2", "nnet", "NeuralNetTools",
              "e1071", "corrplot", "gridExtra")

for (p in packages) {
  if (!requireNamespace(p, quietly = TRUE)) {
    install.packages(p, repos = "https://cloud.r-project.org")
  }
}



library(ggplot2)
library(nnet)
library(NeuralNetTools)
library(e1071)
library(corrplot)
library(gridExtra)



set.seed(123)



data <- read.csv(file.choose())



head(data)



dim(data)



str(data)



summary(data)






colSums(is.na(data))



sum(duplicated(data))



data <- na.omit(data)



data <- data[!duplicated(data), ]



data$PatientID <- NULL
data$DoctorInCharge <- NULL



data$Diagnosis <- factor(data$Diagnosis,
                         levels = c(0, 1),
                         labels = c("No Asthma", "Asthma"))





dim(data)
summary(data)
table(data$Diagnosis)



write.csv(data, "Updated_Asthma_Dataset.csv",
          row.names = FALSE)






p1 <- ggplot(data, aes(x = Diagnosis, fill = Diagnosis)) +
  geom_bar(width = 0.6) +
  geom_text(stat = "count",
            aes(label = after_stat(count)),
            vjust = -0.5, size = 5) +
  scale_fill_manual(values = c("#3498DB", "#E74C3C")) +
  labs(title = "Asthma Distribution",
       x = "Diagnosis",
       y = "Number of Patients") +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(hjust = 0.5,
                                  face = "bold"))

print(p1)



p2 <- ggplot(data, aes(x = Age)) +
  geom_histogram(bins = 20,
                 fill = "#2980B9",
                 color = "white") +
  labs(title = "Age Distribution",
       x = "Age",
       y = "Frequency") +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(hjust = 0.5,
                                  face = "bold"))

print(p2)



p3 <- ggplot(data,
             aes(x = factor(Gender), fill = Diagnosis)) +
  geom_bar(position = "dodge", width = 0.7) +
  scale_fill_manual(values = c("#3498DB", "#E74C3C")) +
  labs(title = "Gender and Asthma Distribution",
       x = "Gender",
       y = "Number of Patients") +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(hjust = 0.5,
                                  face = "bold"))

print(p3)



p4 <- ggplot(data,
             aes(x = Diagnosis, y = BMI, fill = Diagnosis)) +
  geom_boxplot(width = 0.5) +
  scale_fill_manual(values = c("#3498DB", "#E74C3C")) +
  labs(title = "BMI Distribution by Diagnosis",
       x = "Diagnosis",
       y = "BMI") +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(hjust = 0.5,
                                  face = "bold"))

print(p4)



numeric_data <- data[sapply(data, is.numeric)]



cor_matrix <- cor(numeric_data)



corrplot(cor_matrix,
         method = "color",
         type = "upper",
         tl.col = "black",
         tl.cex = 0.6,
         tl.srt = 45,
         title = "Correlation Heatmap",
         mar = c(0, 0, 2, 0))






index <- unlist(lapply(
  split(seq_len(nrow(data)), data$Diagnosis),
  function(x) sample(x, floor(0.8 * length(x)))
))



train <- data[index, ]



test <- data[-index, ]



dim(train)
dim(test)



table(train$Diagnosis)
table(test$Diagnosis)



features <- setdiff(names(data), "Diagnosis")



train_mean <- sapply(train[features], mean)
train_sd <- sapply(train[features], sd)



train_scaled <- train
test_scaled <- test



train_scaled[features] <- scale(
  train[features],
  center = train_mean,
  scale = train_sd
)



test_scaled[features] <- scale(
  test[features],
  center = train_mean,
  scale = train_sd
)






lr_model <- glm(Diagnosis ~ .,
                data = train_scaled,
                family = binomial)



summary(lr_model)



lr_prob <- predict(lr_model,
                   newdata = test_scaled,
                   type = "response")



lr_pred <- factor(
  ifelse(lr_prob >= 0.5, "Asthma", "No Asthma"),
  levels = levels(data$Diagnosis)
)



lr_score <- predict(lr_model,
                    newdata = test_scaled,
                    type = "link")



lr_plot_data <- data.frame(
  Score = lr_score,
  Probability = lr_prob,
  Actual = test$Diagnosis
)



p5 <- ggplot(lr_plot_data,
             aes(x = Score, y = Probability)) +
  stat_function(fun = plogis,
                color = "#1565C0",
                linewidth = 1.3) +
  geom_point(aes(color = Actual),
             alpha = 0.6, size = 2) +
  geom_hline(yintercept = 0.5,
             linetype = "dashed",
             color = "red") +
  scale_color_manual(values = c("#2980B9", "#E74C3C")) +
  scale_x_continuous(limits = range(c(-6, 6, lr_score))) +
  scale_y_continuous(limits = c(0, 1)) +
  labs(title = "Logistic Regression",
       subtitle = "Sigmoid Probability Curve",
       x = "Linear Predictor",
       y = "Probability of Asthma") +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(hjust = 0.5,
                                  face = "bold"),
        plot.subtitle = element_text(hjust = 0.5))

print(p5)



lr_cm <- table(Actual = test$Diagnosis,
               Predicted = lr_pred)

print(lr_cm)





library(nnet)


set.seed(123)


mlp_model <- nnet(Diagnosis ~ ., data = train_scaled,
                  size = 5, decay = 0.01,
                  maxit = 500, trace = FALSE)


print(mlp_model)


mlp_pred <- predict(mlp_model, test_scaled, type = "class")


mlp_pred <- factor(mlp_pred, levels = levels(data$Diagnosis))





n <- mlp_model$n[1]
h <- mlp_model$n[2]


total <- (n + 1) * h
w <- matrix(mlp_model$wts[1:total], h, byrow = TRUE)
v <- mlp_model$wts[-(1:total)]


iy <- seq(0.94, 0.04, length.out = n)
hy <- seq(0.83, 0.15, length.out = h)
wx <- seq(0.20, 0.43, length.out = h)


par(mar = c(1, 1, 3, 1))
plot.new()
plot.window(xlim = c(0, 1), ylim = c(0, 1))
title("Multi-Layer Perceptron")


edge <- function(x1, y1, x2, y2, weight) {
  segments(x1, y1, x2, y2,
           col = ifelse(weight > 0, "#24659B90", "#B7472790"),
           lwd = 0.3 + abs(weight) * 0.25)
}


for (j in 1:h) {
  

  edge(0.47, iy, 0.70, hy[j], w[j, -1])
  

  edge(0.70, hy[j], 0.95, 0.49, v[j + 1])
  
  
  edge(0.58, 0.98, 0.70, hy[j], w[j, 1])
  
  
  text(wx[j], iy, round(w[j, -1], 2), cex = 0.65,
       col = ifelse(w[j, -1] > 0, "darkblue", "brown"))
  
  
  text(0.70, hy[j] + 0.045,
       paste("b =", round(w[j, 1], 2)),
       col = "darkgreen", cex = 0.75)
  
 
  text(0.825, (hy[j] + 0.49) / 2 + 0.015,
       round(v[j + 1], 2), cex = 0.8)
}


edge(0.87, 0.98, 0.95, 0.49, v[1])
text(0.92, 0.76, paste("b =", round(v[1], 2)),
     col = "darkgreen", cex = 0.8)


text(0.17, iy, mlp_model$coefnames, adj = 1, cex = 0.7)
text(wx, 0.98, paste0("H", 1:h), font = 2, cex = 0.8)


points(rep(0.47, n), iy, pch = 16, col = "#18344B")


points(rep(0.70, h), hy, pch = 21, bg = "lightblue", cex = 3)
text(0.70, hy, paste0("H", 1:h), cex = 0.8)


points(0.95, 0.49, pch = 21, bg = "mistyrose", cex = 3)
text(0.95, 0.49, "Y", font = 2)
text(0.95, 0.44, "Diagnosis", cex = 0.75)


text(c(0.58, 0.87), 1, "Bias", font = 2)





mlp_cm <- table(Actual = test$Diagnosis,
                Predicted = mlp_pred)


print(mlp_cm)










nb_train <- train
nb_test <- test



categorical <- features[
  sapply(train[features],
         function(x) length(unique(x)) <= 5)
]



for (col in categorical) {
  
  nb_train[[col]] <- factor(train[[col]])
  
  nb_test[[col]] <- factor(
    test[[col]],
    levels = levels(nb_train[[col]])
  )
}



nb_model <- naiveBayes(Diagnosis ~ .,
                       data = nb_train,
                       laplace = 1)



print(nb_model)



nb_pred <- predict(nb_model,
                   newdata = nb_test,
                   type = "class")



nb_pred <- factor(nb_pred,
                  levels = levels(data$Diagnosis))



par(mar = c(1, 1, 3, 1))

plot.new()

plot.window(xlim = c(0, 12),
            ylim = c(0, 15))

title(main = "Naive Bayes Classification Model",
      cex.main = 1.5)



rect(4.3, 13.5, 7.7, 14.7,
     col = "#1F618D",
     border = NA)

text(6, 14.1, "Diagnosis",
     col = "white",
     font = 2,
     cex = 1.2)



feature_names <- names(nb_model$tables)






for (i in seq_along(feature_names)) {
  
  x <- ifelse(i <= 13, 2.7, 9.3)
  
  y <- 12.5 - ((i - 1) %% 13) * 0.95
  
  start_x <- ifelse(i <= 13, 5.4, 6.6)
  
  end_x <- ifelse(i <= 13, 4.9, 7.1)
  
  
  
  
  arrows(start_x, 13.5, end_x, y,
         length = 0.06,
         col = "#85A9C4",
         lwd = 1.2)
  
  rect(x - 2.2, y - 0.35,
       x + 2.2, y + 0.35,
       col = "#D6EAF8",
       border = "#2980B9")
  
  text(x, y, feature_names[i],
       cex = 0.8,
       font = 2)
}



nb_cm <- table(Actual = test$Diagnosis,
               Predicted = nb_pred)

print(nb_cm)







confusion_plot <- function(cm, model_name) {
  
  cm_data <- as.data.frame(cm)
  
  ggplot(cm_data,
         aes(x = Predicted,
             y = Actual,
             fill = Freq)) +
    
    geom_tile(color = "white",
              linewidth = 2) +
    
    geom_text(aes(label = Freq,
                  color = Freq > max(Freq) / 2),
              size = 8,
              fontface = "bold") +
    
    scale_color_manual(values = c("black", "white"),
                       guide = "none") +
    
    scale_fill_gradient(low = "#EAF2F8",
                        high = "#154360") +
    
    scale_y_discrete(
      limits = rev(levels(data$Diagnosis))
    ) +
    
    labs(title = paste(model_name, "Confusion Matrix"),
         x = "Predicted Class",
         y = "Actual Class",
         fill = "Count") +
    
    coord_fixed() +
    
    theme_minimal(base_size = 14) +
    
    theme(plot.title = element_text(
      hjust = 0.5,
      face = "bold"
    ))
}



print(confusion_plot(lr_cm, "Logistic Regression"))



print(confusion_plot(mlp_cm, "Neural Network"))



print(confusion_plot(nb_cm, "Naive Bayes"))






evaluation <- function(cm) {
  

  
  TN <- cm[1, 1]
  

  
  FP <- cm[1, 2]
  

  
  FN <- cm[2, 1]
  

  
  TP <- cm[2, 2]
  
  
  
  accuracy <- (TP + TN) / sum(cm)
  

  
  precision <- ifelse(
    TP + FP == 0,
    0,
    TP / (TP + FP)
  )
  
 
  
  recall <- ifelse(
    TP + FN == 0,
    0,
    TP / (TP + FN)
  )
  
 
  
  f1 <- ifelse(
    precision + recall == 0,
    0,
    2 * precision * recall / (precision + recall)
  )
  

  
  return(round(c(Accuracy = accuracy,
                 Precision = precision,
                 Recall = recall,
                 F1_Score = f1) * 100, 2))
}



comparison <- data.frame(
  Model = c("Logistic Regression",
            "Neural Network",
            "Naive Bayes"),
  
  rbind(evaluation(lr_cm),
        evaluation(mlp_cm),
        evaluation(nb_cm)),
  
  row.names = NULL
)



print(comparison)



table_design <- ttheme_default(
  base_size = 12,
  
  core = list(
    bg_params = list(
      fill = c("#EAF2F8", "#FFFFFF"),
      col = "white"
    )
  ),
  
  colhead = list(
    fg_params = list(
      col = "white",
      fontface = "bold"
    ),
    
    bg_params = list(
      fill = "#1F618D",
      col = "white"
    )
  )
)



comparison_table <- tableGrob(
  comparison,
  rows = NULL,
  theme = table_design
)



grid.arrange(comparison_table,
             top = "Model Performance Comparison (%)")