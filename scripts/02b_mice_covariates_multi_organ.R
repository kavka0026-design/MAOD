#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(mice))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop(
    "Usage: Rscript 02b_mice_covariates_multi_organ.R ",
    "<raw_covariates.csv> <output_directory>"
  )
}

input_file <- normalizePath(args[[1]], mustWork = TRUE)
output_dir <- args[[2]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

seed <- 20260910L
n_imputations <- 20L
n_iterations <- 5L

model1 <- c(
  "total_energy_kcal_day",
  "age_at_recruitment",
  "sex",
  "ethnicity_broad",
  "townsend_deprivation_index",
  "education_years",
  "smoking_status",
  "physical_activity_met_min_week",
  "bmi"
)

model2_extra <- c(
  "hypertension_history",
  "diabetes_history",
  "cerebrovascular_disease_history",
  "other_cardiovascular_disease_history"
)

auxiliary <- "assessment_centre"
required <- c("eid", model1, model2_extra, auxiliary)

raw <- read.csv(input_file, check.names = FALSE)
missing_columns <- setdiff(required, names(raw))
if (length(missing_columns) > 0L) {
  stop("Missing required columns: ", paste(missing_columns, collapse = ", "))
}

dat <- raw[, required, drop = FALSE]
if (anyNA(dat$eid) || anyDuplicated(dat$eid)) {
  stop("eid must be complete and unique")
}

numeric_variables <- c(
  "total_energy_kcal_day",
  "age_at_recruitment",
  "townsend_deprivation_index",
  "education_years",
  "physical_activity_met_min_week",
  "bmi"
)

for (v in numeric_variables) {
  dat[[v]] <- suppressWarnings(as.numeric(dat[[v]]))
}

dat$sex <- factor(dat$sex, levels = c(0, 1))
dat$ethnicity_broad <- factor(
  dat$ethnicity_broad,
  levels = sort(unique(dat$ethnicity_broad[!is.na(dat$ethnicity_broad)]))
)
dat$smoking_status <- factor(dat$smoking_status, levels = c(0, 1, 2))

for (v in model2_extra) {
  dat[[v]] <- factor(dat[[v]], levels = c(0, 1))
}

dat$assessment_centre <- factor(dat$assessment_centre)

missing_before <- data.frame(
  variable = names(dat),
  n = nrow(dat),
  n_missing = vapply(dat, function(x) sum(is.na(x)), integer(1)),
  missing_fraction = vapply(dat, function(x) mean(is.na(x)), numeric(1)),
  stringsAsFactors = FALSE
)
write.csv(
  missing_before,
  file.path(output_dir, "mice_missingness_before.csv"),
  row.names = FALSE
)

methods <- make.method(dat)
methods[] <- ""
methods[c(
  "townsend_deprivation_index",
  "education_years",
  "physical_activity_met_min_week",
  "bmi"
)] <- "pmm"
methods["ethnicity_broad"] <- "polyreg"
methods["smoking_status"] <- "polyreg"

for (v in names(methods)) {
  if (sum(is.na(dat[[v]])) == 0L) {
    methods[[v]] <- ""
  }
}

predictors <- make.predictorMatrix(dat)
predictors[,] <- 0L

predictor_pool <- c(model1, model2_extra, auxiliary)
targets <- names(methods)[methods != ""]
for (target in targets) {
  predictors[target, setdiff(predictor_pool, target)] <- 1L
}

predictors[, "eid"] <- 0L
predictors["eid", ] <- 0L

write.csv(
  data.frame(variable = names(methods), method = unname(methods)),
  file.path(output_dir, "mice_methods.csv"),
  row.names = FALSE
)
write.csv(
  data.frame(target = rownames(predictors), predictors, check.names = FALSE),
  file.path(output_dir, "mice_predictor_matrix.csv"),
  row.names = FALSE
)

cat("Input:", input_file, "\n")
cat("Participants:", nrow(dat), "\n")
cat("Variables passed to mice:", ncol(dat), "\n")
cat("Targets with missing values:", paste(targets, collapse = ", "), "\n")
cat("m:", n_imputations, "\n")
cat("maxit:", n_iterations, "\n")
cat("seed:", seed, "\n")

imp <- mice(
  dat,
  m = n_imputations,
  maxit = n_iterations,
  method = methods,
  predictorMatrix = predictors,
  seed = seed,
  printFlag = TRUE,
  remove.constant = FALSE,
  remove.collinear = FALSE
)

saveRDS(imp, file.path(output_dir, "mice_covariates_m20_maxit5.rds"))

if (!is.null(imp$loggedEvents)) {
  write.csv(
    imp$loggedEvents,
    file.path(output_dir, "mice_logged_events.csv"),
    row.names = FALSE
  )
} else {
  write.csv(
    data.frame(message = "none"),
    file.path(output_dir, "mice_logged_events.csv"),
    row.names = FALSE
  )
}

for (i in seq_len(n_imputations)) {
  completed <- complete(imp, action = i)

  factor_variables <- c(
    "sex",
    "ethnicity_broad",
    "smoking_status",
    model2_extra,
    "assessment_centre"
  )
  for (v in factor_variables) {
    completed[[v]] <- as.integer(as.character(completed[[v]]))
  }

  output_file <- file.path(
    output_dir,
    sprintf("covariates_imputed_%02d.csv.gz", i)
  )
  connection <- gzfile(output_file, open = "wt")
  write.csv(completed, connection, row.names = FALSE)
  close(connection)
  cat("Wrote:", output_file, "\n")
}

completed_checks <- lapply(seq_len(n_imputations), function(i) {
  x <- complete(imp, action = i)
  data.frame(
    imputation = i,
    n_rows = nrow(x),
    n_unique_eid = length(unique(x$eid)),
    n_missing_imputation_targets = sum(is.na(x[, targets, drop = FALSE])),
    stringsAsFactors = FALSE
  )
})
completed_checks <- do.call(rbind, completed_checks)
write.csv(
  completed_checks,
  file.path(output_dir, "mice_completed_dataset_checks.csv"),
  row.names = FALSE
)

trace_pdf <- file.path(output_dir, "mice_trace_plots.pdf")
pdf(trace_pdf, width = 12, height = 8)
print(plot(imp))
dev.off()

metadata <- c(
  paste0("input_file=", input_file),
  paste0("analysis_grain=one row per participant in the common dietary cohort"),
  paste0("n_participants=", nrow(dat)),
  paste0("m=", n_imputations),
  paste0("maxit=", n_iterations),
  paste0("seed=", seed),
  paste0("mice_version=", as.character(packageVersion("mice"))),
  paste0("imputation_targets=", paste(targets, collapse = ";")),
  paste0("foods_in_imputation_model=no"),
  paste0("organ_age_gaps_in_imputation_model=no"),
  paste0("webq_anchor_in_imputation_model=no"),
  paste0("eid_used_as_predictor=no"),
  paste0("shared_across_organs=yes")
)
writeLines(metadata, file.path(output_dir, "mice_run_metadata.txt"))

cat("MICE completed successfully.\n")
