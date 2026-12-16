import Fourier.ComparatorMerge

/-!
# Fixed sorting networks, sizes and boundary conditions

The merge schedule costs at most 2^h(h+1) comparisons on two runs of
size 2^h. An arbitrary list of size 2^h can instead be sorted with at
most 2^h h² comparisons. The public address map may be any injection.
-/

namespace Fourier.Comparator
variable {I : Type*} (key : I → ℤ)

def Ordered (w : Address) (v : ℕ → I) (n : ℕ) :=
  ∀ i j, i < j → j < n → key (v (w i)) ≤ key (v (w j))

theorem of_cuts {w : Address} {v : ℕ → I} {n : ℕ}
    (h : ∀ c, ∃ a ≤ n, Cut key c w v n a) : Ordered key w v n := by
  intro i j hij hj
  obtain ⟨a,_,e⟩ := h (key (v (w j)))
  exact (e i (by omega)).mpr (hij.trans ((e j hj).mp le_rfl))

theorem to_cut (c : ℤ) {w : Address} {v : ℕ → I} {n : ℕ} (h : Ordered key w v n) :
    ∃ a ≤ n, Cut key c w v n a := by
  induction n with
  | zero => exact ⟨0,le_rfl,fun _ e => by omega⟩
  | succ n ih =>
    by_cases t : key (v (w n)) ≤ c
    · refine ⟨n+1,le_rfl,fun i hi => iff_of_true ?_ hi⟩
      rcases Nat.lt_succ_iff.mp hi |>.eq_or_lt with e|e
      · exact e.symm ▸ t
      · exact (h i n e (by omega)).trans t
    · obtain ⟨a,ha,cut⟩ := ih (fun i j hij hj => h i j hij (by omega))
      refine ⟨a,by omega,fun i hi => ?_⟩
      by_cases e : i = n
      · subst i; omega
      · exact cut i (by omega)

theorem merge_sorted (h : ℕ) {w : Address} (hw : Function.Injective w) (v : ℕ → I)
    (lo : Ordered key w v (2^h)) (hi : Ordered key (upper w (2^h)) v (2^h)) :
    Ordered key w (run key (merge h w) v) (2*2^h) := by
  apply of_cuts
  intro c
  obtain ⟨a,ha,e⟩ := to_cut key c lo
  obtain ⟨b,hb,f⟩ := to_cut key c hi
  exact ⟨a+b,by omega,merge_cut key c h hw v ha hb e f⟩

def sort : ℕ → Address → Net
  | 0,_ => []
  | h+1,w => sort h w ++ sort h (upper w (2^h)) ++ merge h w

theorem upper_inj {w : Address} (hw : Function.Injective w) (n : ℕ) :
    Function.Injective (upper w n) :=
  fun _ _ e => Nat.add_left_cancel (hw e)

theorem sort_support (h : ℕ) (w : Address) : Supported w (2^h) (sort h w) := by
  induction h generalizing w with
  | zero => intro g hg; simp [sort] at hg
  | succ h ih =>
    intro g hg
    rw [sort,List.mem_append,List.mem_append] at hg
    rw [pow_succ]
    rcases hg with (hg|hg)|hg
    · obtain ⟨i,hi,j,hj,rfl,e⟩ := ih _ _ hg
      exact ⟨i,by omega,j,by omega,rfl,e⟩
    · obtain ⟨i,hi,j,hj,rfl,e⟩ := ih _ _ hg
      exact ⟨2^h+i,by omega,2^h+j,by omega,rfl,by omega⟩
    · rw [mul_comm]; exact merge_support h w g hg

theorem sort_sorted (h : ℕ) {w : Address} (hw : Function.Injective w) (v : ℕ → I) :
    Ordered key w (run key (sort h w) v) (2^h) := by
  induction h generalizing w v with
  | zero => intro i j _ _; simp at *; omega
  | succ h ih =>
    rw [sort,append,append,pow_succ,mul_comm (2^h)]
    apply merge_sorted key h hw
    · intro i j hi hj
      have e (k : ℕ) (hk : k < 2^h) :
          run key (sort h (upper w (2^h))) (run key (sort h w) v) (w k) =
            run key (sort h w) v (w k) := by
        apply outside key _ (sort_support h _)
        exact fun _ _ => hw.ne (by omega)
      rw [e j hj,e i (by omega)]
      exact ih hw v i j hi hj
    · exact ih (upper_inj hw _) _

theorem sort_price (h : ℕ) (w : Address) : (sort h w).length ≤ 2^h*h^2 := by
  induction h generalizing w with
  | zero => simp [sort]
  | succ h ih =>
    rw [sort,List.length_append,List.length_append,pow_succ]
    apply (Nat.add_le_add (Nat.add_le_add (ih _) (ih _)) (merge_price _ _)).trans
    nlinarith [show 0 ≤ 2^h*h by positivity,show 0 ≤ 2^h by positivity]

/-- The permutation is retained as a product of exactly the switches
actually used by the sorting or merging schedule. -/
def route : Net → (ℕ → I) → Equiv.Perm ℕ
  | [],_ => Equiv.refl _
  | g::s,v =>
    let p := if switch key g v then Equiv.swap g.1 g.2 else Equiv.refl _
    (route s (step key g v)).trans p

theorem routed (s : Net) (v : ℕ → I) (i : ℕ) :
    run key s v i = v (route key s v i) := by
  induction s generalizing v with
  | nil => rfl
  | cons g s ih =>
    rw [run,ih,route,Equiv.trans_apply]
    by_cases h : switch key g v <;> simp [step,h]

theorem route_outside (s : Net) (v : ℕ → I) {i : ℕ}
    (h : ∀ g ∈ s, i ≠ g.1 ∧ i ≠ g.2) : route key s v i = i := by
  induction s generalizing v with
  | nil => rfl
  | cons g gs ih =>
    obtain ⟨hl,hr⟩ := h g (by simp)
    rw [route,Equiv.trans_apply,ih _ (fun _ hh => h _ (List.mem_cons_of_mem _ hh))]
    split
    · exact Equiv.swap_apply_of_ne_of_ne hl hr
    · rfl

end Fourier.Comparator
