import Fourier.ComparatorSort

/-!
# Batched lookup by sort, segmented sum and inverse switches

The correctness statement is indexed in the *original* address space.
Non-injective keys, repeated requests and empty buckets are allowed.
The second low-order key is the request bit. Padding can be any
zero-valued record, including a repeat of an existing key.
-/

namespace Fourier.Comparator
open Segmented
variable {I A : Type*} [AddCommMonoid A] (k : I → ℤ) (ask : I → Bool) (value : I → A)

def rank (i : I) := 2 * k i + (ask i).toNat

def rows (v : ℕ → I) (n : ℕ) := List.ofFn (fun i : Fin n => v i.val)

def accum (v : ℕ → I) : ℕ → ℤ × A
  | 0 => (0,0)
  | j+1 => Segmented.step k value (accum v j) (v j)

theorem fold_rows (v : ℕ → I) (n : ℕ) :
    (rows v n).foldl (Segmented.step k value) (0,0) = accum k value v n := by
  induction n with
  | zero => simp [rows,accum]
  | succ n ih =>
    rw [rows,List.ofFn_succ',List.concat_eq_append,List.foldl_append,List.foldl_cons,List.foldl_nil]
    exact congrArg (fun z => Segmented.step k value z (v n)) ih

theorem take_rows (v : ℕ → I) {j n : ℕ} (hj : j ≤ n) :
    (rows v n).take j = rows v j := by
  apply List.ext_getElem
  · simp [rows,Nat.min_eq_left hj]
  · intro i hi hi'
    simp [rows]

theorem sorted_request (v : ℕ → I) {n j : ℕ} (hj : j < n)
    (sorted : Ordered (rank k ask) id v n)
    (z : ∀ i < n, ask (v i) = true → value (v i) = 0)
    (active : ask (v j) = true) :
    (accum k value v (j+1)).2 =
      ∑ i : Fin n, if k (v i) = k (v j) then value (v i) else 0 := by
  let l := (rows v n).take j
  let r := (rows v n).drop (j+1)
  have hj' : j < (rows v n).length := by simpa [rows]
  have e : rows v n = l ++ v j :: r := by
    have d := List.take_append_drop j (rows v n)
    rw [List.drop_eq_getElem_cons hj',show (rows v n)[j] = v j by simp [rows]] at d
    exact d.symm
  have h : (l ++ v j :: r).Pairwise (fun a b => rank k ask a ≤ rank k ask b) := by
    rw [←e,List.pairwise_iff_getElem]
    intro i t _ ht hit
    simpa [rows] using sorted i t hit (by simpa [rows] using ht)
  have monotone : (l ++ v j :: r).Pairwise (fun a b => k a ≤ k b) := by
    refine h.imp ?_
    intro a b hab
    unfold rank at hab
    cases ha : ask a <;> cases hb : ask b <;> simp [ha,hb] at hab <;> omega
  have tail (a : I) (ha : a ∈ r) (he : k a = k (v j)) : value a = 0 := by
    have t := (List.pairwise_cons.mp (List.pairwise_append.mp h).2.1).1 a ha
    have ae : ask a = true := by
      cases b : ask a
      · simp [rank,b,he,active] at t
      · rfl
    have mem : a ∈ rows v n := by rw [e]; simp [ha]
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp mem
    exact z i i.isLt ae
  have q := request k value l r (v j) monotone tail
  unfold scan at q
  rw [List.getElem_scanl,←e,show l.length = j by simp [l,rows,Nat.min_eq_left hj.le],
      take_rows v hj,fold_rows,Segmented.segment,rows,List.map_ofFn,List.sum_ofFn] at q
  exact congrArg Prod.snd q

variable (score : I → ℤ) {s : Net} (v : ℕ → I) {n : ℕ}

theorem route_lt_iff (hs : Supported id n s) (i : ℕ) :
    route score s v i < n ↔ i < n := by
  have e (j : ℕ) (hj : n ≤ j) : route score s v j = j := by
    apply route_outside
    intro g hg
    obtain ⟨a,ha,b,hb,rfl,_⟩ := hs _ hg
    exact ⟨show j ≠ a by omega,show j ≠ b by omega⟩
  constructor
  · intro hi
    by_contra! hi'
    rw [e _ hi'] at hi
    omega
  · intro hi
    by_contra! hi'
    have h := (route score s v).injective (e _ hi')
    omega

noncomputable def finiteRoute (hs : Supported id n s) : Equiv.Perm (Fin n) :=
  let f : Fin n → Fin n := fun i => ⟨route score s v i,(route_lt_iff score v hs i).mpr i.isLt⟩
  Equiv.ofBijective f (Finite.injective_iff_bijective.mp
    (show Function.Injective f from fun _ _ h =>
      Fin.ext ((route score s v).injective (congrArg Fin.val h))))

def gather (s : Net) (v : ℕ → I) (j : ℕ) : A :=
  (accum k value (run (rank k ask) s v) ((route (rank k ask) s v).symm j+1)).2

theorem gathered (hs : Supported id n s)
    (sorted : Ordered (rank k ask) id (run (rank k ask) s v) n)
    (z : ∀ i < n, ask (v i) = true → value (v i) = 0)
    {j : ℕ} (hj : j < n) (active : ask (v j) = true) :
    gather k ask value s v j =
      ∑ i : Fin n, if k (v i) = k (v j) then value (v i) else 0 := by
  let u := rank k ask
  let w := run u s v
  let t := (route u s v).symm j
  have ht : t < n := (route_lt_iff u v hs t).mp (by simpa [t])
  have back : w t = v j := by simp [w,routed,t]
  have zero (i : ℕ) (hi : i < n) (a : ask (w i) = true) : value (w i) = 0 := by
    rw [show w i = v (route u s v i) from routed _ _ _ _] at a ⊢
    exact z _ ((route_lt_iff u v hs i).mpr hi) a
  refine (sorted_request k ask value w ht sorted zero (back.symm ▸ active)).trans ?_
  rw [back,←Equiv.sum_comp (finiteRoute u v hs)
    (fun i : Fin n => if k (v i) = k (v j) then value (v i) else 0)]
  apply Finset.sum_congr rfl
  intro i _
  rw [show w i = v (route u s v i) from routed _ _ _ _]
  rfl

end Fourier.Comparator
