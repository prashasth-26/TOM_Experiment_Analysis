library(tidyverse)
library(BayesFactor)
library(bayestestR) # Optional: for clean inclusion BF output

data <- read_csv("/Users/prashastht/Projects/TOM_Experiment_Analysis/data/trial_summary/df_trial_summary_all_participants_cleaned.csv")

# summary(data)
# names(data)

clean_data <- data %>%
  filter(failed == FALSE)

table(clean_data$Participant)


clean_data_Exp1 <- subset(clean_data, Participant %in% c(1,2,3,4,5,6))
clean_data_Exp2 <- subset(clean_data, Participant %in% c(7, 8))

# 0. select dataset for either Experiment 1 or Experiment 2
b_data <- clean_data_Exp1
# 1. Convert to a standard data frame
b_data <- as.data.frame(b_data)
# 2. Filter out NA, NaN, Inf, and -Inf values in the dependent variable
b_data <- b_data[is.finite(b_data$mean_distance_to_agent_A), ]
# 3. Format factors
b_data$Participant <- as.factor(b_data$Participant)
b_data$Attentive <- as.factor(b_data$Attentive) # Skip if Feint is continuous
# 4. Run anovaBF
bf_feint <- anovaBF(
  formula = mean_distance_to_agent_A ~ Attentive + Participant,
  data = b_data,
  whichRandom = "Participant"
)
# 5. Output results
summary(bf_feint)
bayesfactor_inclusion(bf_feint)



library(ggplot2)

ggplot(clean_data_Exp2, aes(x = Attentive, y = mean_distance_to_agent_A, fill = Attentive)) +
  # Draw bars showing the mean
  stat_summary(fun = "mean", geom = "bar", alpha = 0.7, width = 0.5) +
  # Draw error bars (+/- 1 Standard Error)
  stat_summary(fun.data = "mean_se", geom = "errorbar", width = 0.2) +
  # Separate into individual panels for Participant 7 and Participant 8
  facet_wrap(~ Participant, labeller = label_both) +
  labs(
    x = "Attentive",
    y = "Mean Distance to Agent A",
    title = "Distance to Agent A: Attentive vs. Non-Attentive"
  ) +
  theme_minimal() +
  theme(legend.position = "none")



ggplot(clean_data_Exp2, aes(x = factor(Participant), y = mean_distance_to_agent_A, fill = Feint)) +
  # Group bars side-by-side using position_dodge
  stat_summary(
    fun = "mean", 
    geom = "bar", 
    position = position_dodge(0.7), 
    width = 0.7, 
    alpha = 0.7
  ) +
  # Align error bars with the dodged bars
  stat_summary(
    fun.data = "mean_se", 
    geom = "errorbar", 
    position = position_dodge(0.7), 
    width = 0.2
  ) +
  labs(
    x = "Participant",
    y = "Mean Distance to Agent A",
    fill = "Feint Condition",
    title = "Distance to Agent A: Feint vs Non-Feint (Exp2)"
  ) +
  theme_minimal()





library(dplyr)
library(ggplot2)

# 1. Categorize turnstile configurations into the 4 experimental groups
plot_data <- clean_data_Exp2 %>%
  mutate(
    # Determine if the turnstiles in front of Subject and Agent are open
    subject_open = if_else(SubjectLeft, T1_open, T2_open),
    agent_open   = if_else(SubjectLeft, T2_open, T1_open),
    
    # Assign each trial to one of the 4 groups
    Config_Group = case_when(
      subject_open & agent_open   ~ "AO + SO",
      agent_open & !subject_open  ~ "AO + SX",
      !agent_open & subject_open  ~ "AX + SO",
      !subject_open & !agent_open ~ "AX + SX"
    ),
    
    # Set explicit factor ordering for the x-axis
    Config_Group = factor(Config_Group, levels = c(
      "AO + SO",
      "AO + SX",
      "AX + SO",
      "AX + SX"
    ))
  )

# 2. Create the grouped barplot
ggplot(plot_data, aes(x = Config_Group, y = mean_distance_to_agent_A, fill = factor(Attentive))) +
  # Draw bars showing the mean
  stat_summary(
    fun = "mean", 
    geom = "bar", 
    position = position_dodge(width = 0.8, preserve = "single"),
    width = 0.7, 
    alpha = 0.7
  ) +
  # Draw error bars (+/- 1 Standard Error)
  stat_summary(
    fun.data = "mean_se", 
    geom = "errorbar", 
    position = position_dodge(width = 0.8, preserve = "single"),
    width = 0.2
  ) +
  labs(
    x = "Turnstile Configuration Group",
    y = "Mean Distance to Agent A",
    fill = "Feint",
    title = "Distance to Agent A across Turnstile Configurations"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 30, hjust = 1) # Tilts x-axis labels slightly for readability
  )







library(dplyr)
library(ggplot2)


# 1. Prepare data and specify the custom factor order
plot_data <- clean_data_Exp2 %>%
  filter(Participant == 8) %>%
  mutate(
    # List your specific T_Configs in the EXACT order you want them to appear on the x-axis
    T_Config = factor(T_Config, levels = c(
      "OOOO",
      "OOOX",
      "XOOO",
      "XOOX",
      "OOXO",
      "OOXX",
      "XOXO",
      "XOXX",
      "OXOO",
      "OXOX",
      "XXOO",
      "XXOX",
      "OXXO",
      "OXXX",
      "XXXO"
    ))
  )


# 2. Create the grouped barplot for each unique T_Config
ggplot(plot_data, aes(x = T_Config, y = mean_distance_to_agent_A, fill = factor(Attentive))) +
  # Draw bars showing the mean
  stat_summary(
    fun = "mean", 
    geom = "bar", 
    position = position_dodge(width = 0.7, preserve = "single"),
    width = 0.7, 
    alpha = 0.7
  ) +
  # Draw error bars (+/- 1 Standard Error)
  stat_summary(
    fun.data = "mean_se", 
    geom = "errorbar", 
    position = position_dodge(width = 0.7, preserve = "single"),
    width = 0.2
  ) +
  labs(
    x = "Turnstile Configuration (T_Config)",
    y = "Mean Distance to Agent - pre-feint",
    fill = "Attentive",
    title = "Distance to Agent A across Turnstile Configurations, Exp2, P2"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1) # Increased angle slightly in case config names are long
  )
