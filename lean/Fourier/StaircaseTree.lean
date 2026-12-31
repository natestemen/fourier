import Fourier.StaircaseTreeChild

/-!
# Accumulation of physical resource charges in the current recursion

Every node charges all its local operations. A child forest is run inside
the parent's reservation. Siblings reuse the same storage. In particular
the number of children does not multiply the memory bound.
-/

noncomputable section
namespace Fourier.Staircase

inductive Forest (budget : Call → List Call → Prop) (n d : ℕ) (A B δ : ℝ) :
    List Call → ℕ → ℕ → ℝ → ℕ → Prop where
  | nil : Forest budget n d A B δ [] 0 0 0 0
  | node {f : Call} {cs fs : List Call}
      {g s gc sc nc gf sf nf : ℕ} {e ec ef : ℝ}
      (valid : f.Valid) (rule : budget f cs)
      (smaller : ∀ c ∈ cs, f.Child c)
      (gate : (g : ℝ) ≤ f.weight * (A * (d : ℝ)^7))
      (space : (s : ℝ) ≤ spaceScale f.width * ((2 * (n : ℝ))^(3/5 : ℝ) * (B * (d : ℝ)^6)))
      (error : e ≤ δ)
      (children : Forest budget n d A B δ cs gc sc ec nc)
      (siblings : Forest budget n d A B δ fs gf sf ef nf) :
      Forest budget n d A B δ (f :: fs) (g + gc + gf) (max (s + sc) sf)
        (e + ec + ef) (1 + nc + nf)

abbrev Account (budget : Call → List Call → Prop) (n d : ℕ) (A B δ : ℝ)
    (c : Call) (gates peak : ℕ) (error : ℝ) (calls : ℕ) :=
  Forest budget n d A B δ [c] gates peak error calls

theorem Call.weight_lower {f : Call} (hv : f.Valid) : 1/100 ≤ f.weight := by
  have hw : (1 : ℝ) ≤ f.width := by exact_mod_cast hv.1
  have hn : (1 : ℝ) ≤ f.ambient := by exact_mod_cast hv.1.trans hv.2
  have h₁ := Real.one_le_rpow hw (by norm_num : (0 : ℝ) ≤ 3/2)
  have h₂ := one_le_mul_of_one_le_of_one_le
    (Real.one_le_rpow hn (by norm_num : (0 : ℝ) ≤ 3/10))
    (Real.one_le_rpow hw (by norm_num : (0 : ℝ) ≤ 6/5))
  unfold Call.weight
  cases f.kind <;> linarith only [h₁,h₂]

variable {budget : Call → List Call → Prop} {n d gates peak calls : ℕ} {A B δ error : ℝ}

/-- The estimate for a forest uses the largest reservation among its roots.
The error bound counts occurrences, including every inverse occurrence. -/
theorem Forest.bounds {fs : List Call}
    (h : Forest budget n d A B δ fs gates peak error calls)
    (contract : ∀ {c cs}, budget c cs → (cs.map Call.weight).sum ≤ (39/40 : ℝ) * c.weight)
    (ha : 0 ≤ A) (hb : 0 ≤ B) :
    (gates : ℝ) ≤ 40 * (fs.map Call.weight).sum * (A * (d : ℝ)^7) ∧
    (calls : ℝ) ≤ 4000 * (fs.map Call.weight).sum ∧
    error ≤ (calls : ℝ) * δ ∧
    ∀ R : ℝ, 0 ≤ R → (∀ f ∈ fs, f.reserve ≤ R) →
      (peak : ℝ) ≤ R * ((2 * (n : ℝ))^(3/5 : ℝ) * (B * (d : ℝ)^6)) := by
  have hg : 0 ≤ A * (d : ℝ)^7 := by positivity
  have hs : 0 ≤ (2 * (n : ℝ))^(3/5 : ℝ) * (B * (d : ℝ)^6) := by positivity
  induction h with
  | nil =>
    simp only [List.map_nil, List.sum_nil, Nat.cast_zero, mul_zero, zero_mul]
    exact ⟨le_rfl,le_rfl,le_rfl,fun _ hr _ => mul_nonneg hr hs⟩
  | @node f cs fs g s gc sc nc gf sf nf e ec ef valid rule smaller gate space err _ _ ihc ihf =>
    obtain ⟨cg,cn,ce,cp⟩ := ihc
    obtain ⟨fg,fn,fe,fp⟩ := ihf
    have hc := contract rule
    simp only [List.map_cons, List.sum_cons, Nat.cast_add, Nat.cast_one, Nat.cast_max]
    refine ⟨?_,?_,?_,?_⟩
    · linarith only [cg,fg,gate,mul_le_mul_of_nonneg_right hc hg]
    · linarith only [cn,fn,hc,Call.weight_lower valid]
    · linarith only [ce,fe,err]
    · intro R hr all
      have bound := all f List.mem_cons_self
      have rem := cp (f.reserve - spaceScale f.width) (sub_nonneg.mpr f.reserve_self)
        (fun c h => le_sub_iff_add_le.mpr (smaller c h).stack)
      have rest := fp R hr (fun a h => all a (List.mem_cons_of_mem _ h))
      apply max_le _ rest
      linarith only [space,rem,mul_le_mul_of_nonneg_right bound hs]

/-- Resource and error bounds for one transform with the root budget.
Only the local sizes and the child rule are used. -/
theorem Account.bound
    (h : Account budget n d A B δ ⟨.fourier,n,n⟩ gates peak error calls)
    (contract : ∀ {c cs}, budget c cs → (cs.map Call.weight).sum ≤ (39/40 : ℝ) * c.weight)
    (ha : 0 ≤ A) (hb : 0 ≤ B) (he : 0 ≤ δ) :
    (gates : ℝ) ≤ 160 * (n : ℝ)^(3/2 : ℝ) * (A * (d : ℝ)^7) ∧
    (peak : ℝ) ≤ 21 * n * (B * (d : ℝ)^6) ∧
    error ≤ 16000 * (n : ℝ)^(3/2 : ℝ) * δ ∧
    (calls : ℝ) ≤ 16000 * (n : ℝ)^(3/2 : ℝ) := by
  obtain ⟨hg,hc,her,hp⟩ := Forest.bounds h contract ha hb
  simp only [List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,add_zero,Call.weight] at hg hc
  have count : (calls : ℝ) ≤ 16000 * (n : ℝ)^(3/2 : ℝ) := by linarith only [hc]
  refine ⟨?_,?_,her.trans (mul_le_mul_of_nonneg_right count he),count⟩
  · linarith only [hg]
  · let f := Call.mk .fourier n n
    have hw := hp f.reserve ((spaceScale_nonneg _).trans f.reserve_self)
      (fun c hc => (List.mem_singleton.mp hc) ▸ le_rfl)
    rw [← mul_assoc] at hw
    exact hw.trans (mul_le_mul_of_nonneg_right (root_space n) (by positivity))

end Fourier.Staircase
