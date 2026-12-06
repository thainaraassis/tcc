import { Navigate, Route, Routes } from "react-router-dom"
import { ArticleLayout } from "@/components/article-layout"
import { PageColumn, ReviewLayout } from "@/components/review-layout"
import { ArticlesPage } from "@/pages/articles"
import { EvaluatePage } from "@/pages/evaluate"
import { HomePage } from "@/pages/home"
import { ReviewsPage } from "@/pages/reviews"
import { HowItWorksPage } from "@/pages/how-it-works"
import { OverviewPage } from "@/pages/overview"
import { ResultsPage } from "@/pages/results"
import { ReviewPage } from "@/pages/review"
import { SummaryPage } from "@/pages/summary"
import { UploadPage } from "@/pages/upload"

export function App() {
  return (
    <Routes>
      <Route path="/r/:reviewId" element={<ReviewLayout />}>
        <Route element={<PageColumn />}>
          <Route index element={<OverviewPage />} />
          <Route path="enviar" element={<UploadPage />} />
          <Route path="artigos" element={<ArticlesPage />} />
          <Route path="avaliar" element={<EvaluatePage />} />
          <Route path="resultados" element={<ResultsPage />} />
          <Route path="revisoes" element={<ReviewsPage />} />
          <Route path="como-funciona" element={<HowItWorksPage />} />
        </Route>
        <Route path="artigos/:articleId" element={<ArticleLayout />}>
          <Route index element={<Navigate to="avaliar" replace />} />
          <Route path="avaliar" element={<ReviewPage />} />
          <Route path="resumo" element={<SummaryPage />} />
        </Route>
      </Route>
      <Route path="*" element={<HomePage />} />
    </Routes>
  )
}

export default App
